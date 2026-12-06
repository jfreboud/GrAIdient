//
// InputSeqTests.swift
// GrAITests
//
// Created by Jean-François Reboud on 03/12/2026.
//

import XCTest
import GrAIdient
import GrAITestsUtils

// -----------------------------------------------------------------------------
// Compare gradients with their numerical approximations.
class InputSeqGradTests: InputSeqMSE1DCase
{
    override func setUp()
    {
        super.setUp()

        optimizerParams.nbLoops = 2
        GrAI.Loop.gradientChecking = true
    }

    private func _buildTrainer() -> GradTrainer
    {
        let trainer = GradTrainer(
            name: "InputSeq",
            params: optimizerParams
        )
        trainer.build()
        {
            (context: ModelContext) in
            buildModel(context: context)
        }
        return trainer
    }

    func testWeightsCPU() throws
    {
        GrAI.Opti.CPU = true
        let trainer = _buildTrainer()
        run(trainer)
    }

    func testWeightsGPU() throws
    {
        let trainer = _buildTrainer()
        run(trainer)
    }

    ///
    /// Compare the gradient of the loss with respect to the input
    /// to its finite differences approximation.
    ///
    func testInputGradientCPU() throws
    {
        GrAI.Loop.gradientChecking = false
        GrAI.Opti.CPU = true

        let context = ModelContext(name: "InputSeq", curID: 0)
        buildModel(context: context)
        let model = Model(model: context.model, modelsPrev: [])
        randomSelectWeightsInitializationScheme(model: model)
        model.initialize(
            params: optimizerParams,
            phase: .Training,
            deviceID: DEVICE_ID
        )
        let firstLayer = model.layers.first as! InputSeq

        let (inputs, nbSamples) = setData(nil, model)
        let groundTruth: [[Double]] = buildData(dim1: nbSamples, dim2: 1)

        model.updateKernel(batchSize: nbSamples)
        try model.forward()
        _ = setLoss(groundTruth, model)
        try model.backward()
        let delta: [Double] = try firstLayer.getDeltaCPU()
        XCTAssertEqual(delta.count, inputs.count)

        let epsilon = 1e-6
        for index in 0..<inputs.count
        {
            var losses = [Double]()
            for shift in [epsilon, -epsilon]
            {
                var shifted = inputs
                shifted[index] += shift
                setInput(shifted, batchSize: nbSamples, model)
                model.updateKernel(batchSize: nbSamples)
                try model.forward()
                losses.append(getLoss(groundTruth, model))
            }
            let approx = (losses[0] - losses[1]) / (2 * epsilon)
            XCTAssertEqual(
                delta[index], approx,
                accuracy: max(1e-8, abs(approx) * 1e-3)
            )
        }
    }
}

// -----------------------------------------------------------------------------
// Compare GPU gradients with CPU ones through time.
class InputSeqFlowTests: InputSeqMSE1DCase
{
    private func _buildTrainer() -> FlowTrainer
    {
        let trainer = FlowTrainer(
            name: "InputSeq",
            params: optimizerParams
        )
        trainer.build()
        {
            (context: ModelContext) in
            buildModel(context: context)
        }
        return trainer
    }

    func testFlow() throws
    {
        let trainer = _buildTrainer()
        run(trainer)
    }

    ///
    /// Compare the forward and the gradient with respect to the input
    /// in the CPU and GPU execution contexts.
    ///
    func testInputDelta() throws
    {
        let trainer = _buildTrainer()
        let modelCPU = trainer.modelCPU
        let modelGPU = trainer.modelGPU
        trainer.initialize()

        GrAI.Opti.CPU = true
        let (inputs, nbSamples) = setData(nil, modelCPU)
        let groundTruth: [[Double]] = buildData(dim1: nbSamples, dim2: 1)
        modelCPU.updateKernel(batchSize: nbSamples)
        try modelCPU.forward()
        _ = setLoss(groundTruth, modelCPU)
        try modelCPU.backward()
        let inputCPU = modelCPU.layers.first as! InputSeq
        let outsCPU: [Float] = inputCPU.getOutsCPU()
        let deltaCPU: [Float] = try inputCPU.getDeltaCPU()

        GrAI.Opti.GPU = true
        _ = setData(inputs, modelGPU)
        modelGPU.updateKernel(batchSize: nbSamples)
        try modelGPU.forward()
        _ = setLoss(groundTruth, modelGPU)
        try modelGPU.backward()
        let inputGPU = modelGPU.layers.first as! InputSeq
        let outsGPU: [Float] = inputGPU.getOutsGPU()
        let deltaGPU: [Float] = try inputGPU.getDeltaGPU()

        XCTAssertEqual(outsCPU, inputs.map { Float($0) })
        XCTAssertEqual(
            Array(outsGPU.prefix(inputs.count)), inputs.map { Float($0) }
        )
        for (value1, value2) in zip(deltaCPU, deltaGPU.prefix(inputs.count))
        {
            XCTAssertEqual(
                value1, value2, accuracy: max(1e-6, abs(value1) * 0.01)
            )
        }
    }

    ///
    /// The biases gradients must not depend on the divisibility
    /// by 4 of the input size, only on the one of the output size.
    ///
    func testFlowBiasesOutputNotMultipleOf4() throws
    {
        nbNeurons = 4
        nbNeuronsOut = 6
        run(_buildTrainer())
    }

    func testFlowBiasesInputNotMultipleOf4() throws
    {
        nbNeurons = 6
        nbNeuronsOut = 8
        run(_buildTrainer())
    }

    func testDataSize() throws
    {
        let context = ModelContext(name: "InputSeq", curID: 0)
        buildModel(context: context)
        let model = Model(model: context.model, modelsPrev: [])
        model.initialize(
            params: optimizerParams,
            phase: .Inference,
            deviceID: DEVICE_ID
        )
        let firstLayer = model.layers.first as! InputSeq
        let data = [Float](repeating: 0.0, count: 2 * sequence * nbNeurons)

        // Wrong number of elements.
        XCTAssertThrowsError(try firstLayer.setDataGPU(
            data, batchSize: 3, sequence: sequence, nbNeurons: nbNeurons
        ))
        // Wrong shape with the right number of elements.
        XCTAssertThrowsError(try firstLayer.setDataGPU(
            data, batchSize: 2, sequence: nbNeurons, nbNeurons: sequence
        ))
        // Batch size greater than the first one.
        try firstLayer.setDataGPU(
            data, batchSize: 2, sequence: sequence, nbNeurons: nbNeurons
        )
        let bigData = [Float](repeating: 0.0, count: 4 * data.count)
        XCTAssertThrowsError(try firstLayer.setDataGPU(
            bigData, batchSize: 8, sequence: sequence, nbNeurons: nbNeurons
        ))
    }

    ///
    /// A serialized model must give the same result once decoded.
    ///
    func testLoad() throws
    {
        let context = ModelContext(name: "InputSeq", curID: 0)
        buildModel(context: context)
        let model = Model(model: context.model, modelsPrev: [])
        model.initialize(
            params: optimizerParams,
            phase: .Inference,
            deviceID: DEVICE_ID
        )

        let data = try PropertyListEncoder().encode(model)
        let baseModel = try PropertyListDecoder().decode(
            BaseModel.self, from: data
        )
        let loaded = Model(model: baseModel, modelsPrev: [])
        loaded.initialize(
            params: optimizerParams,
            phase: .Inference,
            deviceID: DEVICE_ID
        )

        let (inputs, nbSamples) = setData(nil, model)
        _ = setData(inputs, loaded)
        var results = [[Float]]()
        for modelTmp in [model, loaded]
        {
            modelTmp.updateKernel(batchSize: nbSamples)
            try modelTmp.forward()
            let layer = modelTmp.layers[2] as! FullyConnectedSeq
            results.append(layer.getOutsGPU())
        }
        XCTAssertEqual(results[0], results[1])
    }
}

// -----------------------------------------------------------------------------
// Compare Float16 gradients with Float ones through time.
class InputSeqFlowPrecisionTests: InputSeqMSE1DCase
{
    func testFlowPrecision() throws
    {
        let trainer = FlowPrecisionTrainer(
            name: "InputSeq",
            params: optimizerParams
        )
        trainer.build()
        {
            (context: ModelContext) in
            buildModel(context: context)
        }
        run(trainer, diffThreshold: 0.01)
    }
}
