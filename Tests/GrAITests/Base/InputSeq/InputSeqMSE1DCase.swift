//
// InputSeqMSE1DCase.swift
// GrAITests
//
// Created by Jean-François Reboud on 03/12/2026.
//

import XCTest
import GrAIdient
import GrAITestsUtils

///
/// A class that will test a model with a structural hypothesis:
/// the model last layer is a MSE1D layer, the model first layer is an InputSeq.
///
class InputSeqMSE1DCase: XCTestCase, InputSeqCase, IOCase
{
    /// Batch size of data.
    var batchSize: Int = -1
    /// Length of the sequence.
    var sequence: Int = -1
    /// Number of neurons of the input.
    var nbNeurons: Int = -1
    /// Number of neurons of the FullyConnectedSeq output.
    var nbNeuronsOut: Int = -1
    /// Optimizer parameters.
    var optimizerParams = GrAI.Optimizer.Params()

    /// Systematic call before test begins.
    override func setUp()
    {
        batchSize = 5
        sequence = 5
        nbNeurons = 4
        nbNeuronsOut = 8
        _ = MetalKernel.get

        GrAI.Opti.GPU = true
        GrAI.Precision.float = true

        setOptimizerParams(params: &optimizerParams)
        optimizerParams.nbLoops = 3
    }

    ///
    /// Build a model: InputSeq, some sequential layers and a MSE1D.
    ///
    /// - Parameter context: The model context.
    ///
    func buildModel(context: ModelContext)
    {
        let params = GrAI.Model.Params(context: context)

        var layer: LayerSeq = InputSeq(
            sequence: sequence,
            nbNeurons: nbNeurons,
            params: params
        )
        layer = RMSNormSeq(
            layerPrev: layer,
            activation: nil,
            addUnitOffset: false,
            eps: 1e-5,
            params: params
        )
        layer = FullyConnectedSeq(
            layerPrev: layer,
            nbNeurons: nbNeuronsOut,
            activation: nil,
            biases: true,
            params: params
        )

        var head: Layer1D = AvgPoolSeq(layerPrev: layer, params: params)
        head = try! FullyConnected(
            layerPrev: head, nbNeurons: 1,
            activation: nil, biases: true, params: params
        )
        _ = MSE1D(layerPrev: head, params: params)
    }

    ///
    /// A function to create/set ground truth to the model.
    ///
    /// - Parameters:
    ///     - groundTruth: The ground truth to set.
    ///     - model: The model.
    /// - Returns: The ground truth.
    ///
    func setLoss(_ groundTruth: [[Double]]?, _ model: Model) -> [[Double]]
    {
        let lastLayer = model.layers.last as! MSE1D
        let gt: [[Double]]
        if let groundTruthTmp = groundTruth
        {
            gt = groundTruthTmp
        }
        else
        {
            gt = buildData(dim1: getBatchSize(model), dim2: 1)
        }

        if GrAI.Opti.GPU
        {
            try! lastLayer.lossDerivativeGPU(
                gt, batchSize: gt.count, nbNeurons: 1
            )
        }
        else
        {
            try! lastLayer.lossDerivativeCPU(
                gt, batchSize: gt.count, nbNeurons: 1
            )
        }
        return gt
    }

    ///
    /// A function to get loss of a model.
    ///
    /// - Parameters:
    ///     - groundTruth: The ground truth to set.
    ///     - model: The model.
    /// - Returns: The loss value.
    ///
    func getLoss(_ groundTruth: [[Double]], _ model: Model) -> Double
    {
        let lastLayer = model.layers.last as! MSE1D
        if GrAI.Opti.GPU
        {
            return Double(try! lastLayer.getLossGPU(
                groundTruth, batchSize: groundTruth.count, nbNeurons: 1
            ))
        }
        else
        {
            return try! lastLayer.getLossCPU(
                groundTruth, batchSize: groundTruth.count, nbNeurons: 1
            )
        }
    }

    ///
    /// A function to get the gradients of weights approximations..
    ///
    /// - Parameters:
    ///     - groundTruth: The ground truth.
    ///     - model: The model.
    /// - Returns: The gradients of weights approximations.
    ///
    func getGradientsApprox(
        _ groundTruth: [[Double]],
        _ model: Model) -> [Double]
    {
        let lastLayer = model.layers.last as! MSE1D
        return try! lastLayer.collectGradientsApprox(
            groundTruth, batchSize: groundTruth.count, nbNeurons: 1
        )
    }

    ///
    /// Set data to the first layer of the model.
    ///
    /// - Parameters:
    ///     - data: The data to set. Shape ~ (batch, seq, nbNeurons).
    ///     - batchSize: Batch size of the data.
    ///     - model: The model.
    ///
    func setInput(_ data: [Double], batchSize: Int, _ model: Model)
    {
        let firstLayer = model.layers.first as! InputSeq
        if GrAI.Opti.GPU
        {
            try! firstLayer.setDataGPU(
                data, batchSize: batchSize,
                sequence: sequence, nbNeurons: nbNeurons
            )
        }
        else
        {
            try! firstLayer.setDataCPU(
                data, batchSize: batchSize,
                sequence: sequence, nbNeurons: nbNeurons
            )
        }
    }

    ///
    /// A function to create/set data to the model.
    ///
    /// - Parameters:
    ///     - inputs: The data to set.
    ///     - model: The model.
    /// - Returns: (The data, the batch size).
    ///
    func setData(_ inputs: [Double]?, _ model: Model) -> ([Double], Int)
    {
        let ins: [Double]
        if let insTmp = inputs
        {
            ins = insTmp
        }
        else
        {
            let nbElems = getBatchSize(model) * sequence * nbNeurons
            ins = (0..<nbElems).map { _ in Double.random(in: -1.0..<1.0) }
        }

        let nbSamples = ins.count / (sequence * nbNeurons)
        setInput(ins, batchSize: nbSamples, model)
        return (ins, nbSamples)
    }
}
