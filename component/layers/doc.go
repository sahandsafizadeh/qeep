// Layers are the building blocks of a neural network, which transform tensors passed through them.
//
// By design:
//   - Each layer must have exactly one output, regardless of the number of inputs.
//   - Layers must consider the batch dimension.
//   - A layer is responsible for managing its tensors' device.
//   - Tensors and weights must be initialized lazily after the first Forward call.
//   - For now, using layers concurrently is not safe, even for inference.
package layers
