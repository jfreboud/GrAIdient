//
// InputSeq.swift
// GrAIdient
//
// Created by Jean-François Reboud on 03/12/2026.
//

/// Input layer with a sequential shape neural structure, fed with floating point values.
public class InputSeq: LayerSeq
{
    ///
    /// Create a layer with a sequential shape neural structure.
    ///
    /// - Parameters:
    ///     - sequence: Length of the sequence.
    ///     - nbNeurons: Number of neurons.
    ///     - params: Contextual parameters linking to the model.
    ///
    public init(sequence: Int,
                nbNeurons: Int,
                params: GrAI.Model.Params)
    {
        super.init(layerPrev: nil,
                   sequence: sequence,
                   nbNeurons: nbNeurons,
                   params: params)
    }

    ///
    /// Decode from the disk.
    ///
    /// Throw an error if reading from the decoder fails, or
    /// if the data read is corrupted or otherwise invalid.
    ///
    /// - Parameter decoder: The decoder to read data from.
    ///
    public required init(from decoder: Decoder) throws
    {
        try super.init(from: decoder)
    }

    ///
    /// Create a layer with same values as this.
    ///
    /// - Parameters:
    ///     - mapping: Dictionary allowing to find the layer associated to some id.
    ///     This dictionary is particularly useful when the different layers cannot access
    ///     their `layerPrev`.
    ///     - inPlace: Whether hard resources should be copied as is.
    ///
    /// - Returns: A new layer. When `inPlace` is false, `initKernel` is
    /// necessary in order to recreate hard resources.
    ///
    public override func copy(
        mapping: Dictionary<Int, Layer>,
        inPlace: Bool) -> Layer
    {
        if idPrev > -1
        {
            fatalError("InputSeq must be the first layer.")
        }

        let context = ModelContext(name: "", curID: 0)
        let params = GrAI.Model.Params(context: context)
        params.context.curID = id

        return InputSeq(
            sequence: sequence,
            nbNeurons: nbNeurons,
            params: params
        )
    }

    ///
    /// Check the data size.
    ///
    /// Throw an error if data size is not coherent.
    ///
    private func _checkDataSize(
        nbElems: Int,
        batchSize: Int,
        sequence: Int,
        nbNeurons: Int) throws
    {
        if sequence != self.sequence || nbNeurons != self.nbNeurons ||
            nbElems != batchSize * sequence * nbNeurons
        {
            throw LayerError.DataSize
        }
    }

    ///
    /// API to set data in the CPU execution context.
    ///
    /// Throw an error if data size is not coherent.
    ///
    /// - Parameters:
    ///     - data: The input data. Shape ~ (batch, seq, nbNeurons).
    ///     - batchSize: The batch size of data.
    ///     - sequence: Length of the sequence.
    ///     - nbNeurons: Number of neurons.
    ///
    public func setDataCPU<T: BinaryFloatingPoint>(
        _ data: [T],
        batchSize: Int,
        sequence: Int,
        nbNeurons: Int) throws
    {
        try _checkDataSize(
            nbElems: data.count,
            batchSize: batchSize,
            sequence: sequence,
            nbNeurons: nbNeurons
        )
        try checkStateCPU(batchSize: batchSize)

        for elem in 0..<batchSize {
        for seq in 0..<sequence {
        for depth in 0..<nbNeurons
        {
            let offset = depth + nbNeurons * (seq + sequence * elem)
            neurons.get(seq, depth)!.v[elem].out = Double(data[offset])
        }}}
    }

    ///
    /// API to set data in the GPU execution context.
    ///
    /// Throw an error if data size is not coherent.
    ///
    /// - Parameters:
    ///     - data: The input data. Shape ~ (batch, seq, nbNeurons).
    ///     - batchSize: The batch size of data.
    ///     - sequence: Length of the sequence.
    ///     - nbNeurons: Number of neurons.
    ///
    public func setDataGPU<T: BinaryFloatingPoint>(
        _ data: [T],
        batchSize: Int,
        sequence: Int,
        nbNeurons: Int) throws
    {
        try _checkDataSize(
            nbElems: data.count,
            batchSize: batchSize,
            sequence: sequence,
            nbNeurons: nbNeurons
        )

        if let outsTmp = outs,
           batchSize <= 0 ||
            batchSize > outsTmp.nbElems / (sequence * nbNeurons)
        {
            throw LayerError.BatchSize
        }
        try checkStateForwardGPU(batchSize: batchSize)

        // Wait for previous loop to end to avoid race condition.
        _ = outs.download()

        var buffer = data.map { Float($0) }
        outs.initialize(array: &buffer)
    }

    ///
    /// Prepare the neurons for the Gradient Checking in CPU execution context.
    ///
    /// Throw an error if batch size is greater than the first batch size.
    ///
    public override func forwardGCCPU() throws
    {
        try checkStateCPU(batchSize: batchSize)
    }

    ///
    /// Prepare the neurons for the Gradient Checking in GPU execution context.
    ///
    /// Throw an error if batch size is greater than the first batch size.
    ///
    public override func forwardGCGPU() throws
    {
        try checkStateCPU(batchSize: batchSize)
    }
}
