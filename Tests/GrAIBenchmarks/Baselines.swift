//
// Baselines.swift
// GrAIBenchmarks
//

import Foundation
import Metal
import MetalPerformanceShaders
import GrAIdient

///
/// One of the dense products as a plain matrix multiplication C = op(A) op(B).
///
struct Product
{
    let a: MTLBuffer
    let aRows: Int
    let aColumns: Int
    let transposeA: Bool

    let b: MTLBuffer
    let bRows: Int
    let bColumns: Int
    let transposeB: Bool

    let c: FloatBuffer
    let cRows: Int
    let cColumns: Int

    /// Size of the reduced dimension.
    var interior: Int
    {
        return transposeA ? aRows : aColumns
    }

    init(_ operation: Operation,
         shape: DenseShape,
         inputs: FloatBuffer,
         weights: FloatBuffer,
         deltas: FloatBuffer)
    {
        let rows = shape.nbRows
        let nbIn = shape.nbNeuronsPrev
        let nbOut = shape.nbNeurons

        switch operation
        {
        case .forward:
            // Y = X W^T
            (a, aRows, aColumns, transposeA) =
                (inputs.metal, rows, nbIn, false)
            (b, bRows, bColumns, transposeB) =
                (weights.metal, nbOut, nbIn, true)
            (cRows, cColumns) = (rows, nbOut)
        case .backward:
            // dX = D W
            (a, aRows, aColumns, transposeA) =
                (deltas.metal, rows, nbOut, false)
            (b, bRows, bColumns, transposeB) =
                (weights.metal, nbOut, nbIn, false)
            (cRows, cColumns) = (rows, nbIn)
        case .gradients:
            // dW = D^T X
            (a, aRows, aColumns, transposeA) =
                (deltas.metal, rows, nbOut, true)
            (b, bRows, bColumns, transposeB) =
                (inputs.metal, rows, nbIn, false)
            (cRows, cColumns) = (nbOut, nbIn)
        }
        c = FloatBuffer(nbElems: cRows * cColumns, deviceID: 0)
    }
}

private var elementSize: Int
{
    return GrAI.Precision.float16 ?
        MemoryLayout<UInt16>.size : MemoryLayout<Float>.size
}

/// Apple's MPSMatrixMultiplication.
struct MPSBaseline
{
    static func encoder(_ product: Product) -> (MTLCommandBuffer) -> Void
    {
        let device = MetalKernel.get.getDevice(deviceID: 0)
        let type: MPSDataType = GrAI.Precision.float16 ? .float16 : .float32

        func matrix(_ buffer: MTLBuffer, _ rows: Int, _ columns: Int)
            -> MPSMatrix
        {
            let descriptor = MPSMatrixDescriptor(
                rows: rows, columns: columns,
                rowBytes: columns * elementSize, dataType: type
            )
            return MPSMatrix(buffer: buffer, descriptor: descriptor)
        }

        let a = matrix(product.a, product.aRows, product.aColumns)
        let b = matrix(product.b, product.bRows, product.bColumns)
        let c = matrix(product.c.metal, product.cRows, product.cColumns)
        let kernel = MPSMatrixMultiplication(
            device: device,
            transposeLeft: product.transposeA,
            transposeRight: product.transposeB,
            resultRows: product.cRows,
            resultColumns: product.cColumns,
            interiorColumns: product.interior,
            alpha: 1.0,
            beta: 0.0
        )
        return {
            kernel.encode(
                commandBuffer: $0,
                leftMatrix: a, rightMatrix: b, resultMatrix: c
            )
        }
    }
}

///
/// A small kernel on top of `matmul2d` (Metal Performance Primitives), the
/// only access to the matrix units of the M5 GPU.
///
/// Each threadgroup of 4 SIMD-groups computes a 64 x 64 tile of the result,
/// as described in `MPPTensorOpsMatMul2d.h`.
///
final class MatMul2dBaseline
{
    private static let _tile = 64
    private var _pipelines = [String : MTLComputePipelineState]()

    /// Why `matmul2d` cannot be used, if so.
    private(set) var unavailable: String? = nil

    func encoder(_ product: Product) -> ((MTLCommandBuffer) -> Void)?
    {
        guard let pipeline = _pipeline(product) else
        {
            return nil
        }
        var sizes: [UInt32] = [
            UInt32(product.cRows),
            UInt32(product.cColumns),
            UInt32(product.interior)
        ]
        let tile = MatMul2dBaseline._tile
        let grid = MTLSize(
            width: (product.cColumns + tile - 1) / tile,
            height: (product.cRows + tile - 1) / tile,
            depth: 1
        )
        let group = MTLSize(
            width: pipeline.threadExecutionWidth * 4, height: 1, depth: 1
        )
        let c = product.c.metal

        return {
            let encoder = $0.makeComputeCommandEncoder()!
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(product.a, offset: 0, index: 0)
            encoder.setBuffer(product.b, offset: 0, index: 1)
            encoder.setBytes(
                &sizes,
                length: sizes.count * MemoryLayout<UInt32>.size,
                index: 2
            )
            encoder.setBuffer(c, offset: 0, index: 3)
            encoder.dispatchThreadgroups(grid, threadsPerThreadgroup: group)
            encoder.endEncoding()
        }
    }

    private func _pipeline(_ product: Product) -> MTLComputePipelineState?
    {
        let type = GrAI.Precision.float16 ? "half" : "float"
        let key = "\(type) \(product.transposeA) \(product.transposeB)"
        if let pipeline = _pipelines[key]
        {
            return pipeline
        }
        guard #available(macOS 26.0, *) else
        {
            unavailable = "needs macOS 26"
            return nil
        }

        let device = MetalKernel.get.getDevice(deviceID: 0)
        do
        {
            let options = MTLCompileOptions()
            options.languageVersion = .version4_0
            let library = try device.makeLibrary(
                source: MatMul2dBaseline._source(
                    type: type,
                    transposeA: product.transposeA,
                    transposeB: product.transposeB
                ),
                options: options
            )
            let pipeline = try device.makeComputePipelineState(
                function: library.makeFunction(name: "matmul")!
            )
            _pipelines[key] = pipeline
            return pipeline
        }
        catch
        {
            unavailable = "\(error.localizedDescription)"
            return nil
        }
    }

    ///
    /// Tensor extents are listed innermost first: a row-major matrix of
    /// shape (rows, columns) is a tensor of extents (columns, rows).
    ///
    private static func _source(
        type: String, transposeA: Bool, transposeB: Bool) -> String
    {
        // Stored shapes of A and B, given C ~ (M, N) and reduced size K.
        let extentsA = transposeA ? "M, K" : "K, M"
        let extentsB = transposeB ? "K, N" : "N, K"
        // Slice the outer dimension of the tile in each operand.
        let sliceA = transposeA ?
            "A.slice(tgid.y * \(_tile), 0)" : "A.slice(0, tgid.y * \(_tile))"
        let sliceB = transposeB ?
            "B.slice(0, tgid.x * \(_tile))" : "B.slice(tgid.x * \(_tile), 0)"

        return """
        #include <metal_stdlib>
        #include <metal_tensor>
        #include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
        using namespace metal;
        using namespace mpp::tensor_ops;

        kernel void matmul(
            device \(type) * a [[ buffer(0) ]],
            device \(type) * b [[ buffer(1) ]],
            constant uint * sizes [[ buffer(2) ]],
            device \(type) * c [[ buffer(3) ]],
            uint2 tgid [[ threadgroup_position_in_grid ]])
        {
            int M = sizes[0];
            int N = sizes[1];
            int K = sizes[2];

            using Matrix =
                tensor<device \(type), dextents<int, 2>, tensor_inline>;
            Matrix A(a, dextents<int, 2>(\(extentsA)));
            Matrix B(b, dextents<int, 2>(\(extentsB)));
            Matrix C(c, dextents<int, 2>(N, M));

            constexpr auto descriptor = matmul2d_descriptor(
                \(_tile), \(_tile), static_cast<int>(dynamic_extent),
                \(transposeA), \(transposeB));
            matmul2d<descriptor, execution_simdgroups<4>> op;

            auto tileA = \(sliceA);
            auto tileB = \(sliceB);
            auto tileC = C.slice(tgid.x * \(_tile), tgid.y * \(_tile));
            op.run(tileA, tileB, tileC);
        }
        """
    }
}
