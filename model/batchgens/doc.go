// Batch generators yield batches of inputs and targets.
//
// By design:
//   - Each batch must have exactly one target, regardless of the number of inputs.
//   - A batch generator is responsible for managing its tensors' device.
package batchgens
