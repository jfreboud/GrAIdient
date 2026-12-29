//
// TransformerBenchmark.swift
// GrAIBenchmarks
//
// Created by Jean-François Reboud on 21/12/2023.
//

import XCTest
import GrAIdient

/// Time one step of training and of inference of a Vision Transformer model
/// with fake data, in float32 and float16.
///
///     swift test -c release --filter GrAIBenchmarks.TransformerBenchmark
///
final class TransformerBenchmark: XCTestCase
{
    /// Batch size of data.
    let _batchSize = 64
    /// Size of one image (height and width are the same).
    let _size = 224
    /// Number of steps run before the measured ones.
    let _nbWarmUps = 2
    /// Number of measured steps.
    let _nbSteps = 10
    
    ///
    /// Get optimizer parameters for model training.
    ///
    /// - Parameter nbLoops: Number of steps per epoch.
    /// - Returns: The optimizer parameters.
    ///
    func _getOptimizerParams(nbLoops: Int) -> GrAI.Optimizer.Params
    {
        var optimizerParams = GrAI.Optimizer.Params()
        optimizerParams.nbLoops = nbLoops
        
        // Simple optimizer scheduler: always the same optimizer during
        // the training.
        optimizerParams.optimizer = ConstEpochsScheduler(
            GrAI.Optimizer.Class.AdamRectified
        )
        
        // Simple variable scheduler: always the same variable during
        // the training.
        optimizerParams.variables["alpha"] = ConstEpochsVar(
            value: ConstVal(1e-3)
        )
        optimizerParams.variables["lambda"] = ConstEpochsVar(
            value: ConstVal(1e-6)
        )
        
        // Other schedulers can be built thanks to `GrAI.Optimizer.Params`.
        return optimizerParams
    }
    
    ///
    /// Build a multi attention branch.
    ///
    /// - Parameters:
    ///     - layerPrev: previous layer.
    ///     - nbHeads: Number of head in attention branches.
    ///     - hiddenDim: Dimension of neurons in the main branch.
    ///     - params: Contextual parameters linking to the model.
    /// - Returns: The last layer of the branch.
    ///
    func _buildMultiHeadAttention(
        layerPrev: LayerSeq,
        nbHeads: Int,
        hiddenDim: Int,
        params: GrAI.Model.Params) -> LayerSeq
    {
        let qkv: LayerSeq = FullyConnectedSeq(
            layerPrev: layerPrev, nbNeurons: 3 * hiddenDim,
            activation: nil, biases: true,
            params: params
        )
        
        var layerSeq: LayerSeq = try! QuerySelfSeq(
            layerPrev: qkv,
            query: 0, key: 1, nbBlocksPrev: 3, nbHeads: nbHeads,
            params: params
        )
        layerSeq = try! SoftmaxSeq(
            layerPrev: layerSeq, nbHeads: nbHeads,
            params: params
        )
        layerSeq = try! ValueSelfSeq(
            value: qkv, score: layerSeq,
            offset: 2, nbBlocksPrev: 3, nbHeads: nbHeads,
            params: params
        )
        
        layerSeq = FullyConnectedSeq(
            layerPrev: layerSeq, nbNeurons: hiddenDim,
            activation: nil, biases: true,
            params: params
        )
        return layerSeq
    }
    
    ///
    /// Build a simple VisionTransformer model.
    ///
    /// - Parameters:
    ///     - size: The data input size.
    ///     - patch: Size of patch.
    ///     - nbLayers: Number of atttention branches.
    ///     - nbHeads: Number of head in attention branches.
    ///     - hiddenDim: Dimension of neurons in the main branch.
    ///     - mlpDim: Dimension of neurons in the MLP branch.
    ///     - mlpActivation: Activation function in the MLP branch.
    /// - Returns: The model built.
    ///
    func _buildModel(
        size: Int,
        patch: Int,
        nbLayers: Int,
        nbHeads: Int,
        hiddenDim: Int,
        mlpDim: Int,
        mlpActivation: String) -> Model
    {
        let context = ModelContext(name: "VisionTransformer", curID: 0)
        let params = GrAI.Model.Params(context: context)
        
        var layer: Layer2D
        layer = Input2D(
            nbChannels: 3,
            width: size,
            height: size,
            params: params
        )
        
        let extraClass: LayerSeq = Constant2Seq(
            sequence: 1, nbNeurons: hiddenDim, params: params
        )
        
        var layerSeq: LayerSeq = try! FullyConnectedPatch(
            layerPrev: layer, patch: patch, nbNeurons: hiddenDim,
            activation: nil, biases: true,
            params: params
        )
        let sequence = layerSeq.sequence + 1
        
        let posEmbedding: LayerSeq = Constant12Seq(
            sequence: sequence, nbNeurons: hiddenDim, params: params
        )
        
        layerSeq = try! Concat1Seq(
            layersPrev: [extraClass, layerSeq], params: params
        )
        layerSeq = try! SumSeq(
            layersPrev: [layerSeq, posEmbedding], params: params
        )
        
        for _ in 0..<nbLayers
        {
            var layerInput = layerSeq
            
            layerSeq = LayerNormSeq(
                layerPrev: layerSeq, activation: nil, params: params
            )
            
            layerSeq = _buildMultiHeadAttention(
                layerPrev: layerSeq,
                nbHeads: nbHeads, hiddenDim: hiddenDim,
                params: params
            )
            
            layerSeq = try! SumSeq(
                layersPrev: [layerSeq, layerInput], params: params
            )
            layerInput = layerSeq
            
            layerSeq = LayerNormSeq(
                layerPrev: layerSeq, activation: nil, params: params
            )
            
            layerSeq = FullyConnectedSeq(
                layerPrev: layerSeq, nbNeurons: mlpDim,
                activation: mlpActivation, biases: true,
                params: params
            )
            
            layerSeq = FullyConnectedSeq(
                layerPrev: layerSeq, nbNeurons: hiddenDim,
                activation: nil, biases: true,
                params: params
            )
            
            layerSeq = try! SumSeq(
                layersPrev: [layerSeq, layerInput], params: params
            )
        }
        
        layerSeq = LayerNormSeq(
            layerPrev: layerSeq, activation: nil, params: params
        )
        
        var head: Layer1D = AvgPoolSeq(layerPrev: layerSeq, params: params)
        
        head = try! FullyConnected(
            layerPrev: head, nbNeurons: 1,
            activation: ReLU.str, biases: true,
            params: params
        )
        
        _ = MSE1D(layerPrev: head, params: params)
        
        // Retrieve base model in the context and initialize a
        // real model (with `layerPrev` links updated).
        let model = Model(model: context.model, modelsPrev: [])
        return model
    }
    
    ///
    /// Run the warm-up steps then the measured ones.
    ///
    /// - Parameter step: One step, which may return before the GPU is done.
    /// - Returns: The median, the smallest and the largest durations in seconds.
    ///
    private func _measure(
        _ step: () throws -> Void)
        rethrows -> (median: Double, min: Double, max: Double)
    {
        var durations = [Double]()
        for i in 0..<_nbWarmUps + _nbSteps
        {
            try autoreleasepool
            {
                let start = DispatchTime.now().uptimeNanoseconds
                try step()
                synchronize()
                let end = DispatchTime.now().uptimeNanoseconds
                
                if i >= _nbWarmUps
                {
                    durations.append(Double(end - start) * 1e-9)
                }
            }
        }
        durations.sort()
        let median = (
            durations[(_nbSteps - 1) / 2] + durations[_nbSteps / 2]
        ) / 2.0
        return (median, durations.first!, durations.last!)
    }
    
    /// Random images, in the current precision.
    private func _buildData() -> FloatBuffer
    {
        let nbElems = _batchSize * 3 * _size * _size
        let data = FloatBuffer(nbElems: nbElems, deviceID: 0, shared: true)
        var dataBuffer = (0..<nbElems).map { _ in Float.random(in: -1..<1) }
        data.initialize(array: &dataBuffer)
        return data
    }
    
    ///
    /// Train a ViT-S/16 model.
    ///
    /// - Returns: The durations of a step and the loss of the last one.
    ///
    private func _train() throws
        -> (time: (median: Double, min: Double, max: Double), loss: Float)
    {
        // Get optimizer parameters for iterating over batch size elements.
        let params = _getOptimizerParams(nbLoops: _batchSize)
        
        // Build a model with randomly initialized weights.
        let transformer = _buildModel(
            size: _size,
            patch: 16,
            nbLayers: 12,
            nbHeads: 6,
            hiddenDim: 384,
            mlpDim: 4 * 384,
            mlpActivation: ReLU.str
        )
        
        // Initialize for training.
        transformer.initialize(params: params, phase: .Training)
        
        let firstLayer: Input2D = transformer.layers.first as! Input2D
        let lastLayer: MSE1D = transformer.layers.last as! MSE1D
        
        // Initialize the ground truth once and for all.
        let groundTruth = FloatBuffer(
            nbElems: _batchSize, deviceID: 0, shared: true
        )
        var gtBuffer = (0..<_batchSize).map
        {
            Float($0 < _batchSize / 2 ? 0.0 : 1.0)
        }
        groundTruth.initialize(array: &gtBuffer)
        
        // Initialize data once and for all.
        let data = _buildData()
        
        var loss: Float = 0.0
        let time = try _measure
        {
            // Reset gradient validity for backward pass
            // and update the batch size (although here it stays the same).
            transformer.updateKernel(batchSize: _batchSize)
            
            // Set data.
            try firstLayer.setDataGPU(
                data,
                batchSize: _batchSize,
                nbChannels: 3,
                height: _size,
                width: _size
            )
            
            // Forward.
            try transformer.forward()
            
            // Apply loss derivative.
            try lastLayer.lossDerivativeGPU(
                groundTruth,
                batchSize: _batchSize,
                nbNeurons: 1
            )
            
            // Backward.
            try transformer.backward()
            
            // Update weights.
            try transformer.update()
            
            // Get loss result.
            // Note that backward is explicitly
            // enabled by `applyGradient` whereas `getLoss` is
            // just an indicator.
            loss = try lastLayer.getLossGPU(
                groundTruth,
                batchSize: _batchSize,
                nbNeurons: 1
            )
            
            // Update internal step.
            // This is not mandatory except if we used another
            // optimizer scheduler: see `_getOptimizerParams`.
            transformer.incStep()
        }
        return (time, loss)
    }
    
    ///
    /// Evaluate a ViT-B/16 model.
    ///
    /// - Returns: The durations of a step and the predictions of the last one.
    ///
    private func _evaluate() throws
        -> (time: (median: Double, min: Double, max: Double), preds: [Float])
    {
        // Build a model with randomly initialized weights.
        let transformer = _buildModel(
            size: _size,
            patch: 16,
            nbLayers: 12,
            nbHeads: 12,
            hiddenDim: 768,
            mlpDim: 4 * 768,
            mlpActivation: ReLU.str
        )
        
        // Initialize for inference.
        transformer.initKernel(phase: .Inference)
        
        let firstLayer: Input2D = transformer.layers.first as! Input2D
        let lastLayer: MSE1D = transformer.layers.last as! MSE1D
        
        // Initialize data once and for all.
        let data = _buildData()
        
        var preds = [Float]()
        let time = try _measure
        {
            // Update the batch size (although here it stays the same).
            transformer.updateKernel(batchSize: _batchSize)
            
            // Set data.
            try firstLayer.setDataGPU(
                data,
                batchSize: _batchSize,
                nbChannels: 3,
                height: _size,
                width: _size
            )
            
            // Forward.
            try transformer.forward()
            
            // Get predictions.
            preds = [Float](lastLayer.outs.download()[0..<_batchSize])
            preds = preds.map { 1.0 / (1.0 + exp(-$0)) } // Sigmoid.
        }
        return (time, preds)
    }
    
    func testVisionTransformer() throws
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
        
        let start = Date()
        
        emit("# Vision Transformer")
        emit("")
        environment().forEach(emit)
        emit("")
        emit("Time of one step in ms on a batch of \(_batchSize) images of " +
             "\(_size) x \(_size),")
        emit("over \(_nbSteps) steps after \(_nbWarmUps) warm-up steps. " +
             "Training: ViT-S/16, forward,")
        emit("backward and update. Inference: ViT-B/16, forward.")
        emit("")
        emit("| Precision | Phase | median | min | max |")
        emit("|---|---|---:|---:|---:|")
        
        func row(
            _ precision: String, _ phase: String,
            _ time: (median: Double, min: Double, max: Double))
        {
            emit("| \(precision) | \(phase) | " + String(
                format: "%.0f | %.0f | %.0f |",
                time.median * 1e3, time.min * 1e3, time.max * 1e3
            ))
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
            
            try autoreleasepool
            {
                let training = try _train()
                row(precision, "training", training.time)
                XCTAssert(
                    training.loss.isFinite,
                    "\(precision): loss is \(training.loss)."
                )
            }
            try autoreleasepool
            {
                let inference = try _evaluate()
                row(precision, "inference", inference.time)
                XCTAssert(
                    inference.preds.allSatisfy { $0.isFinite },
                    "\(precision): predictions are not finite."
                )
            }
        }
        
        emit("")
        emit(String(format: "Total: %.0f s.", -start.timeIntervalSinceNow))
        
        try save(report, prefix: "transformer")
        #endif
    }
}
