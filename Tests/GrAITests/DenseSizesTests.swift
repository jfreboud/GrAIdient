//
// DenseSizesTests.swift
// GrAITests
//

import XCTest
import Accelerate
@testable import GrAIdient

/// Sizes of one dense layer and of its input.
private struct DenseCase
{
    let batchSize: Int
    let sequence: Int
    let nbNeuronsPrev: Int
    let nbNeurons: Int

    init(_ batchSize: Int, _ sequence: Int,
         _ nbNeuronsPrev: Int, _ nbNeurons: Int)
    {
        self.batchSize = batchSize
        self.sequence = sequence
        self.nbNeuronsPrev = nbNeuronsPrev
        self.nbNeurons = nbNeurons
    }
}

/// (batch, sequence, input width, output width) of `FullyConnectedSeq`.
private let SEQUENCE_CASES: [DenseCase] = [
    // flSeq48: batch multiple of 8, input width multiple of 4.
    DenseCase(8, 1, 32, 20),
    DenseCase(8, 8, 64, 64),
    DenseCase(8, 9, 68, 65),
    DenseCase(16, 17, 260, 131),
    DenseCase(8, 32, 2048, 512),
    // flSeq4: other batch, input width multiple of 4.
    DenseCase(1, 1, 68, 65),
    DenseCase(1, 1, 2048, 512),
    DenseCase(3, 5, 60, 63),
    DenseCase(4, 16, 64, 64),
    DenseCase(5, 13, 68, 66),
    DenseCase(12, 25, 132, 200),
    // Scalar: input width not multiple of 4.
    DenseCase(1, 1, 65, 67),
    DenseCase(8, 8, 63, 64),
    DenseCase(5, 13, 65, 66),
    DenseCase(3, 67, 131, 129)
]

/// (batch, 1, input width, output width) of `FullyConnected`.
private let FLAT_CASES: [DenseCase] = [
    DenseCase(1, 1, 65, 67),
    DenseCase(5, 1, 63, 60),
    DenseCase(64, 1, 64, 64),
    DenseCase(65, 1, 260, 131),
    DenseCase(256, 1, 2048, 512)
]

///
/// Compare the GPU dense products with Accelerate in Double precision, for
/// sizes below, equal to and above 64 x 64 tiles.
///
class DenseSizesTests: XCTestCase
{
    override func setUp()
    {
        _ = MetalKernel.get
        GrAI.Opti.GPU = true
        GrAI.Precision.float = true
        GrAI.Gradient.batch = true
    }

    override func tearDown()
    {
        GrAI.Precision.float = true
        GrAI.Opti.matmul2d = true
    }

    func testFloat32() throws
    {
        // Worst measured error: 1.9e-6 (forward, 2048 -> 512, 256 rows).
        try _checkAll(tolerance: 5e-6)
    }
    
    /// The generic kernels, used before macOS 26.
    func testFloat32WithoutMatMul2d() throws
    {
        GrAI.Opti.matmul2d = false
        try _checkAll(tolerance: 5e-6)
    }

    func testFloat16() throws
    {
        GrAI.Precision.float16 = true
        // Worst measured error: 1.8e-2 (forward, 2048 -> 512, 256 rows).
        try _checkAll(tolerance: 4e-2)
    }
    
    func testFloat16WithoutMatMul2d() throws
    {
        GrAI.Opti.matmul2d = false
        GrAI.Precision.float16 = true
        try _checkAll(tolerance: 4e-2)
    }
    
    /// Kernels that fail to build are silently replaced by the generic ones.
    func testMatMul2dIsBuilt() throws
    {
        guard #available(macOS 26.0, *),
              MetalKernel.get.getDevice(deviceID: 0).supportsFamily(.metal4)
        else
        {
            throw XCTSkip("`matmul2d` needs macOS 26 and Metal 4.")
        }
        for float16 in [false, true]
        {
            if float16
            {
                GrAI.Precision.float16 = true
            }
            for kernel in [
                "flSeqMatMulForward",
                "flMatMulBackward",
                "flMatMulBatchDerWeights"
            ]
            {
                XCTAssert(
                    MetalKernel.get.hasKernel(kernel, deviceID: 0), kernel
                )
            }
        }
    }

    ///
    /// A forward with a batch smaller than the allocated one must leave the
    /// remaining outputs untouched, even with a partial tile.
    ///
    func testForwardSmallerBatch() throws
    {
        let context = ModelContext(name: "DenseBatch", curID: 0)
        let params = GrAI.Model.Params(context: context)
        let (sequence, nbIn, nbOut) = (13, 68, 66)
        
        let input = InputSeq(
            sequence: sequence, nbNeurons: nbIn, params: params
        )
        let layer = FullyConnectedSeq(
            layerPrev: input, nbNeurons: nbOut,
            activation: nil, biases: true, params: params
        )
        layer.initLinks([input])
        layer.weightsCPU = [Float](repeating: 1.0, count: nbOut * (nbIn + 1))
        layer.initWeightsGPU()
        
        input.batchSize = 8
        layer.batchSize = 8
        try input.checkStateForwardGPU(batchSize: 8)
        try layer.checkStateForwardGPU(batchSize: 8)
        
        var inputs = [Float](repeating: 1.0, count: 8 * sequence * nbIn)
        input.outs.initialize(array: &inputs)
        var sentinel = [Float](repeating: -1.0, count: 8 * sequence * nbOut)
        layer.outs.initialize(array: &sentinel)
        
        input.batchSize = 3
        layer.batchSize = 3
        try layer.forwardGPU()
        
        let outs = layer.outs.download()
        let computed = 3 * sequence * nbOut
        // 68 inputs and one bias, all equal to 1.
        XCTAssert(outs[..<computed].allSatisfy { $0 == Float(nbIn + 1) })
        XCTAssert(outs[computed...].allSatisfy { $0 == -1.0 })
    }
    
    ///
    /// The backward of `FullyConnected` adds to deltas which are not dirty and
    /// to accumulated gradients. A batch smaller than the allocated one must
    /// leave the remaining deltas untouched, even with a partial tile.
    ///
    func testFlatAccumulation() throws
    {
        for float16 in [false, true]
        {
            if float16
            {
                GrAI.Precision.float16 = true
            }
            for matmul2d in [true, false]
            {
                GrAI.Opti.matmul2d = matmul2d
                try _checkFlatAccumulation()
            }
        }
    }

    private func _checkFlatAccumulation() throws
    {
        let context = ModelContext(name: "DenseAccumulation", curID: 0)
        let params = GrAI.Model.Params(context: context)
        let (nbIn, nbOut) = (68, 66)

        let input = Input1D(nbNeurons: nbIn, params: params)
        let layer = try FullyConnected(
            layerPrev: input, nbNeurons: nbOut,
            activation: nil, biases: false, params: params
        )
        layer.initLinks([input])
        layer.weightsCPU = [Float](repeating: 1.0, count: nbOut * nbIn)
        layer.initWeightsGPU()

        input.computeDelta = true
        input.batchSize = 70
        layer.batchSize = 70
        try input.checkStateForwardGPU(batchSize: 70)
        try layer.checkStateForwardGPU(batchSize: 70)
        try layer.checkStateBackwardGPU(batchSize: 70)
        try input.checkStateBackwardGPU(batchSize: 70)

        var inputs = [Float](repeating: 1.0, count: 70 * nbIn)
        input.outs.initialize(array: &inputs)
        var deltas = [Float](repeating: 1.0, count: 70 * nbOut)
        layer.delta.initialize(array: &deltas)
        var sentinel = [Float](repeating: -1.0, count: 70 * nbIn)
        input.delta.initialize(array: &sentinel)

        input.batchSize = 3
        layer.batchSize = 3

        // First pass: overwrite both.
        input.dirty = true
        layer.accumulateDeltaWeights = false
        try layer.backwardGPU()
        // Second pass: add to both.
        input.dirty = false
        layer.accumulateDeltaWeights = true
        try layer.backwardGPU()
        layer.dirty = false

        // 2 passes of 66 neurons, then 2 passes of 3 rows, all equal to 1.
        let delta: [Float] = input.delta.download()
        let computed = 3 * nbIn
        XCTAssert(delta[..<computed].allSatisfy { $0 == Float(2 * nbOut) })
        XCTAssert(delta[computed...].allSatisfy { $0 == -1.0 })

        let grads: [Float] = try layer.getDeltaWeightsGPU()
        XCTAssert(grads.allSatisfy { $0 == 6.0 })
    }

    private func _checkAll(tolerance: Double) throws
    {
        for (i, sizes) in SEQUENCE_CASES.enumerated()
        {
            try _check(sizes, flat: false, seed: i, tolerance: tolerance)
        }
        for (i, sizes) in FLAT_CASES.enumerated()
        {
            try _check(sizes, flat: true, seed: i, tolerance: tolerance)
        }
    }

    ///
    /// Run one forward and one backward pass of a single dense layer, then
    /// compare its four products with the reference.
    ///
    private func _check(
        _ sizes: DenseCase, flat: Bool, seed: Int, tolerance: Double) throws
    {
        let batchSize = sizes.batchSize
        let nbIn = sizes.nbNeuronsPrev
        let nbOut = sizes.nbNeurons
        let rows = batchSize * sizes.sequence

        var generator = Generator(seed: UInt64(seed))
        let weights = generator.values(nbOut * nbIn, scale: 0.05)
        let biases = generator.values(nbOut, scale: 1.0)
        var inputs = generator.values(rows * nbIn, scale: 1.0)
        var deltas = generator.values(rows * nbOut, scale: 1.0)

        let context = ModelContext(name: "DenseSizes", curID: 0)
        let params = GrAI.Model.Params(context: context)

        // `layerPrev` is a weak reference that only `initLinks` sets.
        let input: Layer
        let layer: Layer
        let products: () throws -> [[Float]]
        if flat
        {
            let inputTmp = Input1D(nbNeurons: nbIn, params: params)
            let layerTmp = try FullyConnected(
                layerPrev: inputTmp, nbNeurons: nbOut,
                activation: nil, biases: true, params: params
            )
            layerTmp.initLinks([inputTmp])
            layerTmp.weightsCPU = weights + biases
            layerTmp.initWeightsGPU()
            (input, layer) = (inputTmp, layerTmp)

            products = {
                try inputTmp.checkStateForwardGPU(batchSize: batchSize)
                try layerTmp.checkStateForwardGPU(batchSize: batchSize)
                try layerTmp.checkStateBackwardGPU(batchSize: batchSize)
                inputTmp.outs.initialize(array: &inputs)
                layerTmp.delta.initialize(array: &deltas)

                try layerTmp.forwardGPU()
                try layerTmp.backwardGPU()
                layerTmp.dirty = false
                return [
                    layerTmp.outs.download(),
                    inputTmp.delta.download(),
                    try layerTmp.getDeltaWeightsGPU()
                ]
            }
        }
        else
        {
            let inputTmp = InputSeq(
                sequence: sizes.sequence, nbNeurons: nbIn, params: params
            )
            let layerTmp = FullyConnectedSeq(
                layerPrev: inputTmp, nbNeurons: nbOut,
                activation: nil, biases: true, params: params
            )
            layerTmp.initLinks([inputTmp])
            layerTmp.weightsCPU = weights + biases
            layerTmp.initWeightsGPU()
            (input, layer) = (inputTmp, layerTmp)

            products = {
                try inputTmp.checkStateForwardGPU(batchSize: batchSize)
                try layerTmp.checkStateForwardGPU(batchSize: batchSize)
                try layerTmp.checkStateBackwardGPU(batchSize: batchSize)
                inputTmp.outs.initialize(array: &inputs)
                layerTmp.delta.initialize(array: &deltas)

                try layerTmp.forwardGPU()
                try layerTmp.backwardGPU()
                layerTmp.dirty = false
                return [
                    layerTmp.outs.download(),
                    inputTmp.delta.download(),
                    try layerTmp.getDeltaWeightsGPU()
                ]
            }
        }
        input.batchSize = batchSize
        layer.batchSize = batchSize
        input.computeDelta = true
        input.dirty = true

        let w = weights.map { Double($0) }
        let x = inputs.map { Double($0) }
        let d = deltas.map { Double($0) }

        let results = try products()
        // The weights gradients are followed by the biases gradients.
        let outs = results[0]
        let deltaPrev = results[1]
        let weightsGrad = Array(results[2].prefix(nbOut * nbIn))
        let biasesGrad = Array(results[2].dropFirst(nbOut * nbIn))

        // Y = X W^T + b
        var outsRef = _product(x, _transpose(w, nbOut, nbIn), rows, nbOut, nbIn)
        for i in 0..<outsRef.count
        {
            outsRef[i] += Double(biases[i % nbOut])
        }
        // dX = D W
        let deltaPrevRef = _product(d, w, rows, nbIn, nbOut)
        // dW = D^T X
        let weightsGradRef = _product(
            _transpose(d, rows, nbOut), x, nbOut, nbIn, rows
        )
        // db = sum of the rows of D
        var biasesGradRef = [Double](repeating: 0.0, count: nbOut)
        for i in 0..<d.count
        {
            biasesGradRef[i % nbOut] += d[i]
        }

        let name = (flat ? "FullyConnected" : "FullyConnectedSeq") +
            " (batch \(batchSize), sequence \(sizes.sequence), " +
            "\(nbIn) -> \(nbOut), " +
            (GrAI.Precision.float16 ? "float16)" : "float32)")
        let checks: [(String, [Float], [Double])] = [
            ("forward", outs, outsRef),
            ("backward delta", deltaPrev, deltaPrevRef),
            ("weights gradients", weightsGrad, weightsGradRef),
            ("biases gradients", biasesGrad, biasesGradRef)
        ]
        for (product, result, reference) in checks
        {
            guard result.count == reference.count else
            {
                XCTFail("\(name), \(product): \(result.count) values " +
                        "instead of \(reference.count).")
                continue
            }
            let error = _error(result, reference)
            var bound = tolerance
            // Worst measured error with `matmul2d`: 6.2e-4 in float16,
            // where it accumulates in a higher precision. The biases
            // gradients and the backward of `FullyConnectedSeq` do not use it.
            let matMulProduct = product == "forward" ||
                (flat && product != "biases gradients")
            if matMulProduct && GrAI.Precision.float16 &&
                GrAI.Opti.matmul2d && MetalKernel.get.hasKernel(
                    "flSeqMatMulForward", deviceID: 0
                )
            {
                bound = 2e-3
            }
            // Also false when the error is NaN.
            XCTAssert(
                error <= bound,
                "\(name), \(product): error \(error) above \(bound)."
            )
        }
    }

    /// C = A B, with C ~ (rows, columns) and A ~ (rows, interior).
    private func _product(
        _ a: [Double], _ b: [Double],
        _ rows: Int, _ columns: Int, _ interior: Int) -> [Double]
    {
        var c = [Double](repeating: 0.0, count: rows * columns)
        vDSP_mmulD(
            a, 1, b, 1, &c, 1,
            vDSP_Length(rows), vDSP_Length(columns), vDSP_Length(interior)
        )
        return c
    }

    /// Transpose of A ~ (rows, columns).
    private func _transpose(
        _ a: [Double], _ rows: Int, _ columns: Int) -> [Double]
    {
        var c = [Double](repeating: 0.0, count: a.count)
        vDSP_mtransD(a, 1, &c, 1, vDSP_Length(columns), vDSP_Length(rows))
        return c
    }

    /// Largest absolute difference relative to the largest reference value.
    private func _error(_ result: [Float], _ reference: [Double]) -> Double
    {
        var diff = 0.0
        var scale = 0.0
        for (value, valueRef) in zip(result, reference)
        {
            if value.isNaN
            {
                return Double.nan
            }
            diff = max(diff, abs(Double(value) - valueRef))
            scale = max(scale, abs(valueRef))
        }
        return diff / scale
    }
}

/// Deterministic values, identical on every machine.
private struct Generator
{
    private var _state: UInt64

    init(seed: UInt64)
    {
        _state = 0x9E3779B97F4A7C15 &+ seed
    }

    /// Values in [-scale, scale].
    mutating func values(_ count: Int, scale: Float) -> [Float]
    {
        return (0..<count).map
        {
            _ in
            _state ^= _state << 13
            _state ^= _state >> 7
            _state ^= _state << 17
            let unit = Float(_state >> 40) / Float(1 << 24)
            return scale * (2.0 * unit - 1.0)
        }
    }
}
