//
// SAEBenchmark.swift
// GrAIBenchmarks
//

import XCTest
import GrAIdient

/// Time one training step of a sparse autoencoder with fake activations, in
/// float32 and float16, with and without `matmul2d`.
///
///     swift test -c release --filter GrAIBenchmarks.SAEBenchmark
///
final class SAEBenchmark: XCTestCase
{
    /// Number of tokens in one step.
    let _batchSize = 1024
    /// Width of the activations and size of the dictionary.
    let _nbNeurons = 2048
    let _nbFeatures = 8 * 2048
    /// Number of steps run before the measured ones.
    let _nbWarmUps = 5
    /// Number of measured steps.
    let _nbSteps = 20

    ///
    /// Train the autoencoder: a ReLU encoder, a linear decoder, the squared
    /// error and Adam. The sparsity penalty is left out: its cost is linear in
    /// the number of features of a step.
    ///
    /// - Returns: The median duration of a step in seconds and the last loss.
    ///
    private func _train() throws -> (time: Double, loss: Float)
    {
        var optimizerParams = GrAI.Optimizer.Params()
        optimizerParams.nbLoops = _batchSize
        optimizerParams.optimizer = ConstEpochsScheduler(
            GrAI.Optimizer.Class.AdamRectified
        )
        optimizerParams.variables["alpha"] = ConstEpochsVar(
            value: ConstVal(1e-4)
        )
        optimizerParams.variables["lambda"] = ConstEpochsVar(
            value: ConstVal(0.0)
        )

        let context = ModelContext(name: "SAE", curID: 0)
        let params = GrAI.Model.Params(context: context)

        var layer: Layer1D = Input1D(nbNeurons: _nbNeurons, params: params)
        layer = try FullyConnected(
            layerPrev: layer, nbNeurons: _nbFeatures,
            activation: ReLU.str, biases: true, params: params
        )
        layer = try FullyConnected(
            layerPrev: layer, nbNeurons: _nbNeurons,
            activation: nil, biases: true, params: params
        )
        _ = MSE1D(layerPrev: layer, params: params)

        let model = Model(model: context.model, modelsPrev: [])
        model.initialize(params: optimizerParams, phase: .Training)

        let firstLayer = model.layers.first as! Input1D
        let lastLayer = model.layers.last as! MSE1D

        // An autoencoder reconstructs its input.
        let nbElems = _batchSize * _nbNeurons
        let data = FloatBuffer(nbElems: nbElems, deviceID: 0, shared: true)
        var values = (0..<nbElems).map { _ in Float.random(in: -1..<1) }
        data.initialize(array: &values)

        var durations = [Double]()
        var loss: Float = 0.0
        for i in 0..<_nbWarmUps + _nbSteps
        {
            try autoreleasepool
            {
                let start = DispatchTime.now().uptimeNanoseconds

                model.updateKernel(batchSize: _batchSize)
                try firstLayer.setDataGPU(
                    data, batchSize: _batchSize, nbNeurons: _nbNeurons
                )
                try model.forward()
                try lastLayer.lossDerivativeGPU(
                    data, batchSize: _batchSize, nbNeurons: _nbNeurons
                )
                try model.backward()
                try model.update()
                model.incStep()
                synchronize()

                let end = DispatchTime.now().uptimeNanoseconds
                if i >= _nbWarmUps
                {
                    durations.append(Double(end - start) * 1e-9)
                }
            }
        }
        // Read the loss out of the measured steps.
        loss = try lastLayer.getLossGPU(
            data, batchSize: _batchSize, nbNeurons: _nbNeurons
        )
        durations.sort()
        let median = (
            durations[(_nbSteps - 1) / 2] + durations[_nbSteps / 2]
        ) / 2.0
        return (median, loss)
    }

    func testSparseAutoencoder() throws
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
        // Settings are global: restore them for the tests that follow.
        defer
        {
            GrAI.Precision.float = true
            GrAI.Opti.matmul2d = true
        }
        GrAI.Gradient.batch = true

        emit("# Sparse autoencoder training step")
        emit("")
        environment().forEach(emit)
        emit("")
        emit("\(_nbNeurons) -> \(_nbFeatures) -> \(_nbNeurons), " +
             "\(_batchSize) tokens per step, median of \(_nbSteps) steps.")
        emit("")
        emit("| Precision | matmul2d | step (ms) | tokens/s |")
        emit("|---|---|---:|---:|")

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
            for matmul2d in [false, true]
            {
                GrAI.Opti.matmul2d = matmul2d
                try autoreleasepool
                {
                    let training = try _train()
                    emit("| \(precision) | \(matmul2d ? "on" : "off") | " +
                         String(
                            format: "%.1f | %.0f |",
                            training.time * 1e3,
                            Double(_batchSize) / training.time
                         ))
                    XCTAssert(
                        training.loss.isFinite,
                        "\(precision): loss is \(training.loss)."
                    )
                }
            }
        }

        try save(report, prefix: "sae")
        #endif
    }
}
