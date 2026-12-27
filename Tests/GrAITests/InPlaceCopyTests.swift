//
// InPlaceCopyTests.swift
// GrAITests
//
// Created by Jean-François Reboud on 25/12/2026.
//

import XCTest
import GrAIdient
import GrAITestsUtils

/// What a model computes during one forward and backward pass.
private struct Pass
{
    /// Outputs of the layer under test.
    var outs: [Float] = []
    /// Gradient of the loss with respect to the input of a sequential model.
    var delta: [Float] = []
    /// Gradients of all the weights (GPU only).
    var grads: [Float] = []
}

private func _data(_ nbElems: Int, seed: Int) -> [Float]
{
    return (0..<nbElems).map
    {
        sin(Float($0 * (seed + 1) % 1009) * 0.7 + Float(seed))
    }
}

private func _assertEqual(
    _ values: [Float], _ expected: [Float], _ name: String,
    file: StaticString = #filePath, line: UInt = #line)
{
    XCTAssertEqual(values.count, expected.count, name, file: file, line: line)
    let nbWrong = zip(values, expected).filter
    {
        !(abs($0 - $1) <= max(1e-6, abs($1) * 1e-3))
    }.count
    XCTAssertEqual(
        nbWrong, 0, "\(name): \(nbWrong) wrong values out of \(values.count)",
        file: file, line: line
    )
}

private func _assertEqual(
    _ pass: Pass, _ expected: Pass,
    file: StaticString = #filePath, line: UInt = #line)
{
    _assertEqual(pass.outs, expected.outs, "outs", file: file, line: line)
    _assertEqual(pass.delta, expected.delta, "delta", file: file, line: line)
    _assertEqual(pass.grads, expected.grads, "grads", file: file, line: line)
}

private func _gradsGPU(_ model: Model) -> [Float]
{
    var grads = [Float]()
    for layer in model.layers
    {
        if let layerUpdate = layer as? LayerUpdate,
           !(layer is Input1D), !(layer is Input2D)
        {
            for buffers in layerUpdate.collectWeightsGPU()
            {
                grads += buffers.g.download()
            }
        }
    }
    return grads
}

private func _optimizerParams() -> GrAI.Optimizer.Params
{
    var params = GrAI.Optimizer.Params()
    setOptimizerParams(params: &params)
    return params
}

/// Copy a model, weights and statistics included.
private func _clone(_ model: Model) -> Model
{
    let newModel = Model.copy(models: [model], inPlace: false)[0]
    newModel.initialize(
        params: _optimizerParams(), phase: .Training, deviceID: 0
    )
    return newModel
}

/// Finish setting up a model created in place.
private func _setup(_ model: Model) -> Model
{
    model.setupOptimizers(params: _optimizerParams())
    model.phase = .Training
    return model
}

// -----------------------------------------------------------------------------
// MARK: - Sequential layers.

private enum NormSeq: CaseIterable
{
    case RMS, Layer
}

private let _nbNeurons = 64

/// InputSeq, a normalization, AvgPoolSeq and MSE1D.
private func _buildSeq(_ norm: NormSeq, sequence: Int) -> Model
{
    let context = ModelContext(name: "InPlaceSeq", curID: 0)
    let params = GrAI.Model.Params(context: context)

    var layer: LayerSeq = InputSeq(
        sequence: sequence, nbNeurons: _nbNeurons, params: params
    )
    let weights = _data(2 * _nbNeurons, seed: 7).map { 1.5 + $0 }
    switch norm
    {
    case .RMS:
        let normLayer = RMSNormSeq(
            layerPrev: layer, activation: nil,
            addUnitOffset: false, eps: 1e-5, params: params
        )
        let weightsRMS = [Float](weights[0..<_nbNeurons])
        if GrAI.Opti.GPU
        {
            normLayer.weightsGPU = weightsRMS
        }
        else
        {
            normLayer.weightsCPU = weightsRMS
        }
        layer = normLayer
    case .Layer:
        let normLayer = LayerNormSeq(
            layerPrev: layer, activation: nil, params: params
        )
        if GrAI.Opti.GPU
        {
            normLayer.weightsGPU = weights
        }
        else
        {
            normLayer.weightsCPU = weights
        }
        layer = normLayer
    }
    let head = AvgPoolSeq(layerPrev: layer, params: params)
    _ = MSE1D(layerPrev: head, params: params)

    let model = Model(model: context.model, modelsPrev: [])
    model.initialize(
        params: _optimizerParams(), phase: .Training, deviceID: 0
    )
    return model
}

private func _forwardSeq(
    _ model: Model, sequence: Int, batchSize: Int, seed: Int) throws
{
    let input = model.layers.first as! InputSeq
    let data = _data(batchSize * sequence * _nbNeurons, seed: seed)
    if GrAI.Opti.GPU
    {
        try input.setDataGPU(
            data, batchSize: batchSize,
            sequence: sequence, nbNeurons: _nbNeurons
        )
    }
    else
    {
        try input.setDataCPU(
            data, batchSize: batchSize,
            sequence: sequence, nbNeurons: _nbNeurons
        )
    }
    model.updateKernel(batchSize: batchSize)
    try model.forward()
}

private func _backwardSeq(_ model: Model, batchSize: Int) throws -> Pass
{
    let loss = model.layers.last as! MSE1D
    let groundTruth = [[Float]](
        repeating: _data(_nbNeurons, seed: 3), count: batchSize
    )
    if GrAI.Opti.GPU
    {
        try loss.lossDerivativeGPU(
            groundTruth, batchSize: batchSize, nbNeurons: _nbNeurons
        )
    }
    else
    {
        try loss.lossDerivativeCPU(
            groundTruth, batchSize: batchSize, nbNeurons: _nbNeurons
        )
    }
    try model.backward()

    let input = model.layers.first as! InputSeq
    let norm = model.layers[1] as! LayerSeq
    if GrAI.Opti.GPU
    {
        return Pass(
            outs: norm.getOutsGPU(),
            delta: try input.getDeltaGPU(),
            grads: _gradsGPU(model)
        )
    }
    return Pass(
        outs: norm.getOutsCPU(), delta: try input.getDeltaCPU()
    )
}

private func _passSeq(
    _ model: Model, sequence: Int, batchSize: Int, seed: Int) throws -> Pass
{
    try _forwardSeq(
        model, sequence: sequence, batchSize: batchSize, seed: seed
    )
    return try _backwardSeq(model, batchSize: batchSize)
}

// -----------------------------------------------------------------------------
// MARK: - Image layers.

private enum Norm2D: CaseIterable
{
    case BN, Instance, AdaIN, Conv, Deconv
}

private let _nbChannels = 3

/// Input2D, a convolution, the layer under test and MSE2D.
private func _build2D(_ norm: Norm2D, size: Int) -> Model
{
    return _build2D(size: size)
    {
        (layerPrev: Layer2D, params: GrAI.Model.Params) -> Layer2D in

        switch norm
        {
        case .BN:
            return BN2D(
                layerPrev: layerPrev, activation: nil, params: params
            )
        case .Instance:
            return InstanceNorm2D(
                layerPrev: layerPrev, activation: nil, params: params
            )
        case .AdaIN:
            var style: Layer1D = Input1D(nbNeurons: 8, params: params)
            style = try! FullyConnected(
                layerPrev: style, nbNeurons: 2 * _nbChannels,
                activation: nil, biases: true, params: params
            )
            return try! AdaIN(
                layersPrev: [layerPrev, style], params: params
            )
        case .Conv:
            return Convolution2D(
                layerPrev: layerPrev, size: 3, nbChannels: _nbChannels,
                stride: 1, activation: nil, biases: false, bn: true,
                params: params
            )
        case .Deconv:
            return Deconvolution2D(
                layerPrev: layerPrev, size: 3, nbChannels: _nbChannels,
                stride: 1, activation: nil, biases: false, bn: true,
                params: params
            )
        }
    }
}

private func _build2D(
    size: Int,
    layer: (Layer2D, GrAI.Model.Params) -> Layer2D) -> Model
{
    let context = ModelContext(name: "InPlace2D", curID: 0)
    let params = GrAI.Model.Params(context: context)

    let input = Input2D(
        nbChannels: _nbChannels, width: size, height: size, params: params
    )
    let conv = Convolution2D(
        layerPrev: input, size: 1, nbChannels: _nbChannels, stride: 1,
        activation: nil, biases: true, bn: false, params: params
    )
    _ = try! MSE2D(layerPrev: layer(conv, params), params: params)

    let model = Model(model: context.model, modelsPrev: [])
    model.initialize(
        params: _optimizerParams(), phase: .Training, deviceID: 0
    )
    return model
}

private func _forward2D(
    _ model: Model, batchSize: Int, seed: Int) throws
{
    let input = model.layers.first as! Input2D
    let size = input.height
    let data = _data(batchSize * _nbChannels * size * size, seed: seed)
    if GrAI.Opti.GPU
    {
        try input.setDataGPU(
            data, batchSize: batchSize,
            nbChannels: _nbChannels, height: size, width: size,
            format: .Neuron
        )
    }
    else
    {
        try input.setDataCPU(
            data, batchSize: batchSize,
            nbChannels: _nbChannels, height: size, width: size,
            format: .Neuron
        )
    }
    for layer in model.layers
    {
        if let style = layer as? Input1D
        {
            let dataStyle = (0..<batchSize).map
            {
                _data(8, seed: seed + $0)
            }
            if GrAI.Opti.GPU
            {
                try style.setDataGPU(
                    dataStyle, batchSize: batchSize, nbNeurons: 8
                )
            }
            else
            {
                try style.setDataCPU(
                    dataStyle, batchSize: batchSize, nbNeurons: 8
                )
            }
        }
    }
    model.updateKernel(batchSize: batchSize)
    try model.forward()
}

private func _backward2D(_ model: Model, batchSize: Int) throws -> Pass
{
    let loss = model.layers.last as! MSE2D
    let layer = loss.layerPrev as! Layer2D
    let nbChannels = layer.nbChannels
    let size = layer.height
    let groundTruth = _data(
        batchSize * nbChannels * size * size, seed: 3
    )
    if GrAI.Opti.GPU
    {
        try loss.lossDerivativeGPU(
            groundTruth, batchSize: batchSize,
            nbChannels: nbChannels, height: size, width: size,
            format: .Neuron
        )
    }
    else
    {
        try loss.lossDerivativeCPU(
            groundTruth, batchSize: batchSize,
            nbChannels: nbChannels, height: size, width: size,
            format: .Neuron
        )
    }
    try model.backward()

    var pass = Pass()
    for elem in 0..<batchSize
    {
        let outs: [Float] = GrAI.Opti.GPU ?
            layer.getOutsGPU(elem: elem) : layer.getOutsCPU(elem: elem)
        pass.outs += outs
    }
    if GrAI.Opti.GPU
    {
        pass.grads = _gradsGPU(model)
    }
    else
    {
        // Gradient with respect to the output of the first convolution.
        let conv = model.layers[1] as! Layer2D
        for elem in 0..<batchSize
        {
            let delta: [Float] = try conv.getDeltaCPU(elem: elem)
            pass.delta += delta
        }
    }
    return pass
}

private func _pass2D(
    _ model: Model, batchSize: Int, seed: Int) throws -> Pass
{
    try _forward2D(model, batchSize: batchSize, seed: seed)
    return try _backward2D(model, batchSize: batchSize)
}

private func _resize(
    _ model: Model, size: Int, inPlace: Bool) -> Model
{
    return Model.resize(
        models: [model],
        imageWidth: size, imageHeight: size,
        inPlace: inPlace
    )[0]
}

// -----------------------------------------------------------------------------
// MARK: - Tests.

///
/// Models copied in place share their weights but not their computation
/// buffers.
///
class InPlaceCopyTests: XCTestCase
{
    override func setUp()
    {
        super.setUp()
        _ = MetalKernel.get

        GrAI.Opti.GPU = true
        GrAI.Precision.float = true
    }

    /// Compare an enlarged in place copy with a freshly built model.
    private func _checkEnlargedSeq(
        _ norm: NormSeq,
        sequence: (Int, Int), batchSize: (Int, Int)) throws
    {
        let model = _buildSeq(norm, sequence: sequence.0)
        _ = try _passSeq(
            model, sequence: sequence.0, batchSize: batchSize.0, seed: 0
        )

        let fresh = _buildSeq(norm, sequence: sequence.1)
        let expected = try _passSeq(
            fresh, sequence: sequence.1, batchSize: batchSize.1, seed: 1
        )

        let copy = _setup(Model.updateSeq(
            models: [model], sequence: sequence.1, inPlace: true
        )[0])
        let pass = try _passSeq(
            copy, sequence: sequence.1, batchSize: batchSize.1, seed: 1
        )
        _assertEqual(pass, expected)
    }

    func testRMSNormSeqSequenceGPU() throws
    {
        try _checkEnlargedSeq(.RMS, sequence: (4, 4096), batchSize: (1, 1))
    }

    func testRMSNormSeqBatchGPU() throws
    {
        try _checkEnlargedSeq(.RMS, sequence: (4, 4), batchSize: (1, 1024))
    }

    func testRMSNormSeqSequenceCPU() throws
    {
        GrAI.Opti.CPU = true
        try _checkEnlargedSeq(.RMS, sequence: (4, 64), batchSize: (1, 1))
    }

    func testLayerNormSeqSequenceGPU() throws
    {
        try _checkEnlargedSeq(.Layer, sequence: (4, 4096), batchSize: (1, 1))
    }

    func testLayerNormSeqBatchGPU() throws
    {
        try _checkEnlargedSeq(.Layer, sequence: (4, 4), batchSize: (1, 1024))
    }

    func testLayerNormSeqSequenceCPU() throws
    {
        GrAI.Opti.CPU = true
        try _checkEnlargedSeq(.Layer, sequence: (4, 64), batchSize: (1, 1))
    }

    /// Forward A, forward B, backward A must be the same as A alone.
    private func _checkInterleavedSeq(_ norm: NormSeq) throws
    {
        let model = _buildSeq(norm, sequence: 8)
        let expected = try _passSeq(
            _clone(model), sequence: 8, batchSize: 2, seed: 0
        )

        let copy = _setup(Model.copy(models: [model], inPlace: true)[0])
        try _forwardSeq(model, sequence: 8, batchSize: 2, seed: 0)
        try _forwardSeq(copy, sequence: 8, batchSize: 2, seed: 5)
        _assertEqual(try _backwardSeq(model, batchSize: 2), expected)
    }

    func testRMSNormSeqInterleavedGPU() throws
    {
        try _checkInterleavedSeq(.RMS)
    }

    func testRMSNormSeqInterleavedCPU() throws
    {
        GrAI.Opti.CPU = true
        try _checkInterleavedSeq(.RMS)
    }

    func testLayerNormSeqInterleavedGPU() throws
    {
        try _checkInterleavedSeq(.Layer)
    }

    func testLayerNormSeqInterleavedCPU() throws
    {
        GrAI.Opti.CPU = true
        try _checkInterleavedSeq(.Layer)
    }

    private func _checkEnlarged2D(
        _ norm: Norm2D, size: (Int, Int), batchSize: (Int, Int)) throws
    {
        let model = _build2D(norm, size: size.0)
        _ = try _pass2D(model, batchSize: batchSize.0, seed: 0)

        let fresh = _resize(model, size: size.1, inPlace: false)
        fresh.initialize(
            params: _optimizerParams(), phase: .Training, deviceID: 0
        )
        let expected = try _pass2D(fresh, batchSize: batchSize.1, seed: 1)

        let copy = _setup(_resize(model, size: size.1, inPlace: true))
        let pass = try _pass2D(copy, batchSize: batchSize.1, seed: 1)
        _assertEqual(pass, expected)
    }

    private func _checkInterleaved2D(_ norm: Norm2D) throws
    {
        let model = _build2D(norm, size: 8)
        let expected = try _pass2D(_clone(model), batchSize: 2, seed: 0)

        let copy = _setup(Model.copy(models: [model], inPlace: true)[0])
        try _forward2D(model, batchSize: 2, seed: 0)
        try _forward2D(copy, batchSize: 2, seed: 5)
        _assertEqual(try _backward2D(model, batchSize: 2), expected)
    }

    func testBN2DSizeGPU() throws
    {
        try _checkEnlarged2D(.BN, size: (4, 128), batchSize: (1, 1))
    }

    func testBN2DBatchGPU() throws
    {
        try _checkEnlarged2D(.BN, size: (4, 4), batchSize: (1, 512))
    }

    func testInstanceNorm2DSizeGPU() throws
    {
        try _checkEnlarged2D(.Instance, size: (4, 128), batchSize: (1, 1))
    }

    func testInstanceNorm2DBatchGPU() throws
    {
        try _checkEnlarged2D(.Instance, size: (4, 4), batchSize: (1, 512))
    }

    func testAdaINSizeGPU() throws
    {
        try _checkEnlarged2D(.AdaIN, size: (4, 128), batchSize: (1, 1))
    }

    func testAdaINBatchGPU() throws
    {
        try _checkEnlarged2D(.AdaIN, size: (4, 4), batchSize: (1, 512))
    }

    func testConvolution2DSizeGPU() throws
    {
        try _checkEnlarged2D(.Conv, size: (4, 128), batchSize: (1, 1))
    }

    func testDeconvolution2DSizeGPU() throws
    {
        try _checkEnlarged2D(.Deconv, size: (4, 128), batchSize: (1, 1))
    }

    func testInstanceNorm2DBatchCPU() throws
    {
        GrAI.Opti.CPU = true
        try _checkEnlarged2D(.Instance, size: (4, 4), batchSize: (1, 4))
    }

    func testAdaINBatchCPU() throws
    {
        GrAI.Opti.CPU = true
        try _checkEnlarged2D(.AdaIN, size: (4, 4), batchSize: (1, 4))
    }

    func testBN2DInterleavedGPU() throws
    {
        try _checkInterleaved2D(.BN)
    }

    func testBN2DInterleavedCPU() throws
    {
        GrAI.Opti.CPU = true
        try _checkInterleaved2D(.BN)
    }

    func testInstanceNorm2DInterleavedGPU() throws
    {
        try _checkInterleaved2D(.Instance)
    }

    func testInstanceNorm2DInterleavedCPU() throws
    {
        GrAI.Opti.CPU = true
        try _checkInterleaved2D(.Instance)
    }

    func testAdaINInterleavedGPU() throws
    {
        try _checkInterleaved2D(.AdaIN)
    }

    func testAdaINInterleavedCPU() throws
    {
        GrAI.Opti.CPU = true
        try _checkInterleaved2D(.AdaIN)
    }

    func testConvolution2DInterleavedGPU() throws
    {
        try _checkInterleaved2D(.Conv)
    }

    func testDeconvolution2DInterleavedGPU() throws
    {
        try _checkInterleaved2D(.Deconv)
    }

    /// An upsampling AdaptiveAvgPool2D has computation buffers too.
    private func _buildPool(size: Int) -> Model
    {
        return _build2D(size: size)
        {
            AdaptiveAvgPool2D(layerPrev: $0, size: 16, params: $1)
        }
    }

    /// The copy looks at a different image size.
    func testAdaptiveAvgPool2DInterleavedSizeGPU() throws
    {
        let model = _buildPool(size: 7)
        // Allocate the buffers before copying.
        let expected = try _pass2D(model, batchSize: 2, seed: 0)

        let copy = _setup(_resize(model, size: 11, inPlace: true))
        try _forward2D(model, batchSize: 2, seed: 0)
        try _forward2D(copy, batchSize: 2, seed: 5)
        _assertEqual(try _backward2D(model, batchSize: 2), expected)
    }

    func testAdaptiveAvgPool2DInterleavedCPU() throws
    {
        GrAI.Opti.CPU = true
        let model = _buildPool(size: 7)
        // Allocate the buffers before copying.
        let expected = try _pass2D(model, batchSize: 2, seed: 0)

        let copy = _setup(Model.copy(models: [model], inPlace: true)[0])
        try _forward2D(model, batchSize: 2, seed: 0)
        try _forward2D(copy, batchSize: 2, seed: 5)
        _assertEqual(try _backward2D(model, batchSize: 2), expected)
    }

    func testAdaptiveAvgPool2DBatchCPU() throws
    {
        GrAI.Opti.CPU = true
        let model = _buildPool(size: 7)
        _ = try _pass2D(model, batchSize: 1, seed: 0)
        let expected = try _pass2D(_clone(model), batchSize: 4, seed: 1)

        let copy = _setup(Model.copy(models: [model], inPlace: true)[0])
        _assertEqual(
            try _pass2D(copy, batchSize: 4, seed: 1), expected
        )
    }

    // -------------------------------------------------------------------------
    // What must remain shared.

    /// Weights updated through one model must be seen by the other.
    private func _checkSharedWeights(
        _ model: Model, _ copy: Model,
        pass: (Model) throws -> Pass) throws
    {
        let layer = model.layers[1] as! LayerUpdate
        let layerCopy = copy.layers[1] as! LayerUpdate

        for modelTmp in [copy, model]
        {
            let before = layer.weightsGPU
            _ = try pass(modelTmp)
            try modelTmp.update()
            modelTmp.incStep()

            XCTAssertNotEqual(layer.weightsGPU, before)
            XCTAssertEqual(layer.weightsGPU, layerCopy.weightsGPU)
        }
    }

    func testSharedWeightsSeq() throws
    {
        for norm in NormSeq.allCases
        {
            for initBefore in [true, false]
            {
                var model = _buildSeq(norm, sequence: 4)
                var copy: Model
                if initBefore
                {
                    copy = _setup(Model.updateSeq(
                        models: [model], sequence: 4, inPlace: true
                    )[0])
                }
                else
                {
                    // Copy before `initKernel`.
                    let params = _optimizerParams()
                    model = _clone(model)
                    let notReady = Model.copy(
                        models: [model], inPlace: false
                    )[0]
                    copy = Model.updateSeq(
                        models: [notReady], sequence: 4, inPlace: true
                    )[0]
                    notReady.initialize(
                        params: params, phase: .Training, deviceID: 0
                    )
                    copy.initialize(
                        params: params, phase: .Training, deviceID: 0
                    )
                    _assertEqual(
                        try _passSeq(
                            copy, sequence: 4, batchSize: 2, seed: 0
                        ),
                        try _passSeq(
                            model, sequence: 4, batchSize: 2, seed: 0
                        )
                    )
                    model = notReady
                    copy = _setup(Model.updateSeq(
                        models: [model], sequence: 4, inPlace: true
                    )[0])
                }
                try _checkSharedWeights(model, copy)
                {
                    try _passSeq($0, sequence: 4, batchSize: 2, seed: 0)
                }
            }
        }
    }

    func testSharedWeightsAndStats2D() throws
    {
        for norm in Norm2D.allCases where norm != .AdaIN
        {
            let model = _build2D(norm, size: 4)
            // Copy before any training step.
            let copy = _setup(_resize(model, size: 8, inPlace: true))

            let layer = model.layers[2] as! LayerUpdate
            let layerCopy = copy.layers[2] as! LayerUpdate
            for modelTmp in [copy, model]
            {
                let before = layer.weightsGPU
                _ = try _pass2D(modelTmp, batchSize: 2, seed: 0)
                try modelTmp.update()
                modelTmp.incStep()

                XCTAssertNotEqual(layer.weightsGPU, before)
                XCTAssertEqual(layer.weightsGPU, layerCopy.weightsGPU)
            }

            if let bn = layer as? BN2D, let bnCopy = layerCopy as? BN2D
            {
                for (seed, modelTmp) in [copy, model].enumerated()
                {
                    let before = bn.statsGPU
                    _ = try _pass2D(modelTmp, batchSize: 2, seed: seed + 1)

                    XCTAssertNotEqual(bn.statsGPU, before)
                    XCTAssertEqual(bn.statsGPU, bnCopy.statsGPU)
                }
            }
        }
    }

    /// The statistics are complete even if only the other model has trained.
    func testSharedStatsInference() throws
    {
        let model = _build2D(.BN, size: 4)
        let copy = _setup(Model.copy(models: [model], inPlace: true)[0])
        _ = try _pass2D(model, batchSize: 2, seed: 0)

        var outs = [[Float]]()
        for modelTmp in [model, copy]
        {
            modelTmp.phase = .Inference
            try _forward2D(modelTmp, batchSize: 2, seed: 1)
            outs.append((modelTmp.layers[2] as! Layer2D).getOutsGPU(elem: 0))
        }
        _assertEqual(outs[1], outs[0], "outs")
        XCTAssertFalse(outs[0].contains { !$0.isFinite })
    }
}
