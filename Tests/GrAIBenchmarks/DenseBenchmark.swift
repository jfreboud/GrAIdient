//
// DenseBenchmark.swift
// GrAIBenchmarks
//

import XCTest
import Metal
import GrAIdient

private func shell(_ command: String) -> String
{
    let process = Process()
    let pipe = Pipe()
    process.executableURL = URL(fileURLWithPath: "/bin/sh")
    process.arguments = ["-c", command]
    process.standardOutput = pipe
    process.standardError = FileHandle.nullDevice
    guard (try? process.run()) != nil else
    {
        return "unknown"
    }
    let data = pipe.fileHandleForReading.readDataToEndOfFile()
    process.waitUntilExit()
    let output = String(data: data, encoding: .utf8) ?? ""
    return output.trimmingCharacters(in: .whitespacesAndNewlines)
}

// -----------------------------------------------------------------------------
// Timing
// -----------------------------------------------------------------------------

/// Wait for every command previously committed to the queue.
private func synchronize()
{
    let command = MetalKernel.get.getQueue(deviceID: 0).makeCommandBuffer()!
    command.commit()
    command.waitUntilCompleted()
}

/// Median duration in seconds of one submission, after a warm-up.
private func medianDuration(_ submit: () throws -> Void) rethrows -> Double
{
    try submit()
    synchronize()

    var durations = [Double]()
    var total = 0.0
    while durations.count < 3 || (total < 0.15 && durations.count < 20)
    {
        let start = DispatchTime.now().uptimeNanoseconds
        try submit()
        synchronize()
        let end = DispatchTime.now().uptimeNanoseconds

        let duration = Double(end - start) * 1e-9
        durations.append(duration)
        total += duration
        // Do not repeat the very slow kernels.
        if duration > 1.0
        {
            break
        }
    }
    durations.sort()
    return durations[durations.count / 2]
}

/// Largest difference with the reference, relative to its largest value.
private func relativeError(_ values: [Float], _ reference: [Float]) -> Float
{
    precondition(values.count == reference.count)
    var difference: Float = 0.0
    var scale: Float = 0.0
    for i in 0..<reference.count
    {
        let delta = abs(values[i] - reference[i])
        // NaN must not be ignored.
        if !(delta <= difference)
        {
            difference = delta
        }
        scale = max(scale, abs(reference[i]))
    }
    return difference / scale
}

// -----------------------------------------------------------------------------
// Benchmark
// -----------------------------------------------------------------------------

/// Time the matrix products of the dense layers against MPS and `matmul2d`.
///
///     swift test -c release --filter GrAIBenchmarks
///
final class DenseBenchmark: XCTestCase
{
    func testDenseProducts() throws
    {
        #if DEBUG
        throw XCTSkip("Benchmarks only run with `-c release`.")
        #else
        var report = [String]()

        func emit(_ line: String)
        {
            print(line)
            fflush(stdout)
            report.append(line)
        }

        _ = MetalKernel.get
        GrAI.Opti.GPU = true
        // Settings are global: leave float precision to the tests that follow.
        defer { GrAI.Precision.float = true }
        GrAI.Gradient.batch = true

        let device = MetalKernel.get.getDevice(deviceID: 0)
        let system = ProcessInfo.processInfo.operatingSystemVersionString
        let commit = shell("git rev-parse --short HEAD")
        let modified = shell("git status --porcelain").isEmpty ?
            "" : " (modified)"
        var matrixUnits = false
        if #available(macOS 26.0, *)
        {
            matrixUnits = device.supportsFamily(.apple10)
        }
        let start = Date()

        emit("# Dense matrix products")
        emit("")
        emit("- GPU: \(device.name), Apple10 family (matrix units): \(matrixUnits)")
        emit("- macOS: \(system)")
        emit("- Commit: \(commit)\(modified)")
        emit("- Power: \(shell("pmset -g batt | head -1"))")
        emit("- Date: \(ISO8601DateFormatter().string(from: start))")
        emit("")
        emit("Time of one product in ms, then effective TFLOPS (2 x rows x in x out).")
        emit("Errors are the largest difference with the float32 result of the layer,")
        emit("relative to its largest value: GrAIdient / MPS / matmul2d.")
        emit("A submission costs about 0.2 ms: the smallest times overestimate the kernel.")
        emit("")

        let matmul2d = MatMul2dBaseline()
        var failures = 0
        /// Float32 results of the layers, computed first.
        var references = [String : [Float]]()

        func cell(_ duration: Double, _ flops: Double) -> String
        {
            return String(
                format: "%8.2f ms %5.2f", duration * 1e3, flops / duration * 1e-12
            )
        }

        for precision in ["float32", "float16"]
        {
            if precision == "float16"
            {
                GrAI.Precision.float16 = true
            }
            else
            {
                GrAI.Precision.float = true
            }
            // Only catches a product that is not the same computation: float16
            // sums of thousands of terms legitimately lose a few percents.
            let tolerance: Float = precision == "float16" ? 1e-1 : 1e-4

            emit("## \(precision)")
            emit("")
            emit("| Layer | Sizes (rows x in x out) | Product " +
                 "| GrAIdient | MPS | matmul2d | errors |")
            emit("|---|---|---|---:|---:|---:|---|")

            for shape in DenseShape.all
            {
                try autoreleasepool
                {
                    let layer = try LayerCase(shape)
                    let weights = FloatBuffer(
                        nbElems: layer.weights.count, deviceID: 0
                    )
                    weights.initialize(array: &layer.weights)

                    for operation in Operation.allCases
                    {
                        let flops = shape.flops
                        let layerTime = try medianDuration {
                            try layer.run(operation)
                        }
                        let result = try layer.result(operation)
                        let key = "\(shape.label) \(operation.rawValue)"
                        if precision == "float32"
                        {
                            references[key] = result
                        }
                        let reference = references[key]!

                        func check(_ values: [Float]) -> String
                        {
                            let error = relativeError(values, reference)
                            var text = String(format: "%.0e", error)
                            if !(error <= tolerance)
                            {
                                text += " FAIL"
                                failures += 1
                            }
                            return text
                        }
                        let layerError = precision == "float32" ?
                            "ref" : check(result)

                        // Each baseline writes into its own result.
                        func product() -> Product
                        {
                            return Product(
                                operation, shape: shape,
                                inputs: layer.inputBuffer,
                                weights: weights,
                                deltas: layer.deltaBuffer
                            )
                        }

                        func baseline(
                            _ product: Product,
                            _ encode: ((MTLCommandBuffer) -> Void)?)
                            -> (String, String)
                        {
                            guard let encode = encode else
                            {
                                return ("n/a", "n/a")
                            }
                            let time = medianDuration
                            {
                                let command = MetalKernel.get
                                    .getQueue(deviceID: 0).makeCommandBuffer()!
                                encode(command)
                                command.commit()
                            }
                            return (
                                cell(time, flops), check(product.c.download())
                            )
                        }

                        let productMPS = product()
                        let mps = baseline(
                            productMPS, MPSBaseline.encoder(productMPS)
                        )
                        let productMPP = product()
                        let mpp = baseline(
                            productMPP, matmul2d.encoder(productMPP)
                        )

                        emit("| \(shape.kind.rawValue), \(shape.label) " +
                             "| \(shape.nbRows) x \(shape.nbNeuronsPrev) " +
                             "x \(shape.nbNeurons) | \(operation.rawValue) " +
                             "| \(cell(layerTime, flops)) | \(mps.0) | \(mpp.0) " +
                             "| \(layerError) / \(mps.1) / \(mpp.1) |")
                    }
                }
            }
            emit("")
        }

        if let reason = matmul2d.unavailable
        {
            emit("matmul2d unavailable: \(reason)")
        }
        emit(String(format: "Total: %.0f s.", -start.timeIntervalSinceNow))

        let path = "matmul-" +
            device.name.replacingOccurrences(of: " ", with: "-") + ".md"
        try (report.joined(separator: "\n") + "\n")
            .write(toFile: path, atomically: true, encoding: .utf8)
        print("Saved to \(path).")

        XCTAssertEqual(failures, 0, "Some results differ from the reference.")
        #endif
    }
}
