// Batch generators yield batches of inputs and targets.
//
// By design:
//   - Each batch has at least one input and exactly one target.
//   - A batch generator is responsible for managing its tensors' device.
package batchgens
