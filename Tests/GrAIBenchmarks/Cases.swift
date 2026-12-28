//
// Cases.swift
// GrAIBenchmarks
//

import Foundation
import GrAIdient

/// The three matrix products of a dense layer.
enum Operation: String, CaseIterable
{
    case forward = "forward"
    case backward = "backward"
    case gradients = "weights grad"
}

/// Sizes of one dense layer and of its input.
struct DenseShape
{
    enum Kind: String
    {
        case sequence = "FullyConnectedSeq"
        case flat = "FullyConnected"
    }

    let label: String
    let kind: Kind
    let nbNeuronsPrev: Int
    let nbNeurons: Int
    let batchSize: Int
    let sequence: Int

    /// Number of rows of the input matrix.
    var nbRows: Int
    {
        return batchSize * sequence
    }

    /// Floating point operations of any of the three products.
    var flops: Double
    {
        return 2.0 * Double(nbRows) * Double(nbNeuronsPrev) * Double(nbNeurons)
    }

    ///
    /// SmolLM3 3B (hidden 2048, intermediate 11008, key/value 4 heads of 128)
    /// and a SAE with a dictionary of 8 x 2048 features.
    ///
    /// 1024 tokens everywhere: a multiple of 8 for the batch of
    /// `FullyConnectedSeq`, so that its fastest kernels are selected.
    ///
    static let all: [DenseShape] = [
        smolLM3("key/value", 2048, 512),
        smolLM3("attention", 2048, 2048),
        smolLM3("MLP up", 2048, 11008),
        smolLM3("MLP down", 11008, 2048),
        sae("SAE encoder", 2048, 16384),
        sae("SAE decoder", 16384, 2048)
    ]

    private static func smolLM3(
        _ label: String, _ nbNeuronsPrev: Int, _ nbNeurons: Int) -> DenseShape
    {
        return DenseShape(
            label: label, kind: .sequence,
            nbNeuronsPrev: nbNeuronsPrev, nbNeurons: nbNeurons,
            batchSize: 8, sequence: 128
        )
    }

    private static func sae(
        _ label: String, _ nbNeuronsPrev: Int, _ nbNeurons: Int) -> DenseShape
    {
        return DenseShape(
            label: label, kind: .flat,
            nbNeuronsPrev: nbNeuronsPrev, nbNeurons: nbNeurons,
            batchSize: 1024, sequence: 1
        )
    }
}

///
/// A dense layer built with the public API of GrAIdient, so that the benchmark
/// runs whatever kernel the layer selects.
///
final class LayerCase
{
    let shape: DenseShape

    /// Data shared with the baselines.
    var weights: [Float]
    var inputs: [Float]
    var deltas: [Float]

    private let _forward: () throws -> Void
    private let _backward: () throws -> Void
    private let _gradients: () throws -> Void
    private let _result: (Operation) throws -> [Float]

    let inputBuffer: FloatBuffer
    let deltaBuffer: FloatBuffer

    init(_ shape: DenseShape) throws
    {
        self.shape = shape

        let weights = LayerCase._random(
            shape.nbNeurons * shape.nbNeuronsPrev, 0.02
        )
        var inputs = LayerCase._random(
            shape.nbRows * shape.nbNeuronsPrev, 1.0
        )
        var deltas = LayerCase._random(shape.nbRows * shape.nbNeurons, 1.0)
        self.weights = weights
        self.inputs = inputs
        self.deltas = deltas

        let context = ModelContext(name: "GrAIBenchmarks", curID: 0)
        let params = GrAI.Model.Params(context: context)
        let batchSize = shape.batchSize

        switch shape.kind
        {
        case .sequence:
            let input = InputSeq(
                sequence: shape.sequence,
                nbNeurons: shape.nbNeuronsPrev,
                params: params
            )
            let layer = FullyConnectedSeq(
                layerPrev: input, nbNeurons: shape.nbNeurons,
                activation: nil, biases: false, params: params
            )
            // `layerPrev` is a weak reference that only `initLinks` sets.
            layer.initLinks([input])
            input.batchSize = batchSize
            layer.batchSize = batchSize

            layer.weightsCPU = weights
            layer.initWeightsGPU()
            try input.checkStateForwardGPU(batchSize: batchSize)
            try layer.checkStateForwardGPU(batchSize: batchSize)
            try layer.checkStateBackwardGPU(batchSize: batchSize)
            input.outs.initialize(array: &inputs)
            layer.delta.initialize(array: &deltas)
            inputBuffer = input.outs
            deltaBuffer = layer.delta

            _forward = { try layer.forwardGPU() }
            _backward = {
                layer.computeDeltaWeights = false
                input.computeDelta = true
                input.dirty = true
                try layer.backwardGPU()
            }
            _gradients = {
                layer.computeDeltaWeights = true
                input.computeDelta = false
                try layer.backwardGPU()
            }
            _result = {
                switch $0
                {
                case .forward:
                    return layer.outs.download()
                case .backward:
                    return input.delta.download()
                case .gradients:
                    layer.dirty = false
                    return try layer.getDeltaWeightsGPU()
                }
            }

        case .flat:
            let input = Input1D(
                nbNeurons: shape.nbNeuronsPrev, params: params
            )
            let layer = try FullyConnected(
                layerPrev: input, nbNeurons: shape.nbNeurons,
                activation: nil, biases: false, params: params
            )
            // `layerPrev` is a weak reference that only `initLinks` sets.
            layer.initLinks([input])
            input.batchSize = batchSize
            layer.batchSize = batchSize

            layer.weightsCPU = weights
            layer.initWeightsGPU()
            try input.checkStateForwardGPU(batchSize: batchSize)
            try layer.checkStateForwardGPU(batchSize: batchSize)
            try layer.checkStateBackwardGPU(batchSize: batchSize)
            input.outs.initialize(array: &inputs)
            layer.delta.initialize(array: &deltas)
            inputBuffer = input.outs
            deltaBuffer = layer.delta

            _forward = { try layer.forwardGPU() }
            _backward = {
                layer.computeDeltaWeights = false
                input.computeDelta = true
                input.dirty = true
                try layer.backwardGPU()
            }
            _gradients = {
                layer.computeDeltaWeights = true
                input.computeDelta = false
                try layer.backwardGPU()
            }
            _result = {
                switch $0
                {
                case .forward:
                    return layer.outs.download()
                case .backward:
                    return input.delta.download()
                case .gradients:
                    layer.dirty = false
                    return try layer.getDeltaWeightsGPU()
                }
            }
        }
    }

    /// Enqueue one product on the GPU.
    func run(_ operation: Operation) throws
    {
        switch operation
        {
        case .forward:
            try _forward()
        case .backward:
            try _backward()
        case .gradients:
            try _gradients()
        }
    }

    /// Wait for the GPU and get the last product computed by the layer.
    func result(_ operation: Operation) throws -> [Float]
    {
        return try _result(operation)
    }

    /// Deterministic values in [-scale, scale], identical on every machine.
    private static func _random(_ count: Int, _ scale: Float) -> [Float]
    {
        var state: UInt64 = 0x9E3779B97F4A7C15 &+ UInt64(count)
        return [Float](unsafeUninitializedCapacity: count) {
            (buffer, initializedCount) in
            for i in 0..<count
            {
                state ^= state << 13
                state ^= state >> 7
                state ^= state << 17
                let unit = Float(state >> 40) / Float(1 << 24)
                buffer[i] = scale * (2.0 * unit - 1.0)
            }
            initializedCount = count
        }
    }
}
