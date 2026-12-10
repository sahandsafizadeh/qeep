// The stream package defines the topology of a neural network in a declarative manner:
// the network is described by how its layers connect, not by how data is passed through them.
// A Stream represents a node in the computational graph, which can be composed with other streams to define that topology.
//
// By design:
//   - A custom layer joins the topology the same way a built-in one does: by wrapping its constructor with NewStreamFunc. See [FC] for an example.
package stream

import (
	"github.com/sahandsafizadeh/qeep/component/layers"
	"github.com/sahandsafizadeh/qeep/component/layers/activations"
	"github.com/sahandsafizadeh/qeep/model/internal/contract"
)

// Input returns an Input layer.
func Input() *Stream {
	initf := func() (contract.Layer, error) {
		return layers.NewInput(), nil
	}

	return NewStream(initf, nil)
}

// Tanh returns a Tanh activation,
// which maps every element x to tanh(x).
func Tanh() StreamFunc {
	initf := func() (contract.Layer, error) {
		return activations.NewTanh(), nil
	}

	return NewStreamFunc(initf)
}

// Sigmoid returns a Sigmoid activation,
// which maps every element x to 1 / (1 + exp(-x)).
func Sigmoid() StreamFunc {
	initf := func() (contract.Layer, error) {
		return activations.NewSigmoid(), nil
	}

	return NewStreamFunc(initf)
}

// Softmax returns a Softmax activation,
// which maps every element x_i to exp(x_i) / sum_j exp(x_j), where j runs along the configured Dim.
func Softmax(conf *activations.SoftmaxConfig) StreamFunc {
	initf := func() (contract.Layer, error) {
		return activations.NewSoftmax(conf)
	}

	return NewStreamFunc(initf)
}

// Relu returns a Relu activation,
// which maps every element x to max(0, x).
func Relu() StreamFunc {
	initf := func() (contract.Layer, error) {
		return activations.NewRelu(), nil
	}

	return NewStreamFunc(initf)
}

// LeakyRelu returns a LeakyRelu activation,
// which maps every element x to x if x >= 0, and to M * x otherwise.
// A nil conf selects the defaults.
func LeakyRelu(conf *activations.LeakyReluConfig) StreamFunc {
	initf := func() (contract.Layer, error) {
		return activations.NewLeakyRelu(conf), nil
	}

	return NewStreamFunc(initf)
}

// Add returns an Add layer,
// which computes the element-wise sum of its two inputs.
func Add() StreamFunc {
	initf := func() (contract.Layer, error) {
		return layers.NewAdd(), nil
	}

	return NewStreamFunc(initf)
}

// Concat returns a Concat layer,
// which joins two or more inputs along the configured Dim.
func Concat(conf *layers.ConcatConfig) StreamFunc {
	initf := func() (contract.Layer, error) {
		return layers.NewConcat(conf)
	}

	return NewStreamFunc(initf)
}

// Dropout returns a Dropout layer,
// which, if its input is gradient-tracked, zeros each element with probability Rate
// and multiplies the rest by 1 / (1 - Rate).
// A nil conf selects the defaults.
func Dropout(conf *layers.DropoutConfig) StreamFunc {
	initf := func() (contract.Layer, error) {
		return layers.NewDropout(conf)
	}

	return NewStreamFunc(initf)
}

// BatchNorm returns a BatchNorm layer,
// which maps its input x to Gamma * (x - mean) / sqrt(var + Eps) + Beta,
// where mean and var are computed separately for each element of the last dimension.
// A gradient-tracked x is normalized by its own statistics, and an untracked one by the moving statistics.
func BatchNorm(conf *layers.BatchNormConfig) StreamFunc {
	initf := func() (contract.Layer, error) {
		return layers.NewBatchNorm(conf)
	}

	return NewStreamFunc(initf)
}

// FC returns a fully connected (dense) layer,
// which maps its input x of shape (batch, inputs) to y = x·W + b of shape (batch, Outputs).
// If Initializers are absent, Weight is initialized with XavierUniform and Bias with zeros.
func FC(conf *layers.FCConfig) StreamFunc {
	initf := func() (contract.Layer, error) {
		return layers.NewFC(conf)
	}

	return NewStreamFunc(initf)
}
