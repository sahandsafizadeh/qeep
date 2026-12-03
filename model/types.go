package model

import (
	"github.com/sahandsafizadeh/qeep/model/internal/contract"
	"github.com/sahandsafizadeh/qeep/model/internal/node"
)

// Model is a neural network built from input and output streams, a loss, and an optimizer.
// It supports training via Fit, inference via Predict, and evaluation via Eval.
type Model struct {
	inputs    []*node.Node
	output    *node.Node
	loss      contract.Loss
	optimizer contract.Optimizer
}

type ModelConfig struct {
	Loss      contract.Loss
	Optimizer contract.Optimizer
}

type FitConfig struct {
	Epochs  int
	Metrics map[string]contract.Metric
}

// Layer is a building block of a neural network, which transforms tensors passed through it.
type Layer = contract.Layer

// WeightedLayer is a Layer that exposes its weights, trainable or not.
type WeightedLayer = contract.WeightedLayer

// Loss measures prediction error on a batch, which is backpropagated to train the model.
type Loss = contract.Loss

// Metric scores predictions across batches, which is used for performance validation.
type Metric = contract.Metric

// Optimizer updates a weight in place using its gradient.
type Optimizer = contract.Optimizer

// BatchGenerator yields batches of inputs and targets.
type BatchGenerator = contract.BatchGenerator
