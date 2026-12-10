# qeep

[![CI](https://github.com/sahandsafizadeh/qeep/actions/workflows/qeep-going.yml/badge.svg?branch=main)](https://github.com/sahandsafizadeh/qeep/actions/workflows/qeep-going.yml)
[![Go Reference](https://pkg.go.dev/badge/github.com/sahandsafizadeh/qeep.svg)](https://pkg.go.dev/github.com/sahandsafizadeh/qeep)

Welcome to **qeep** (pronounced /kēp/)! This project implements a **deep learning framework** in **_Go_**. It allows you to define neural networks in a declarative way while being able to control operations at the tensor level.

## Features

- 📐 _Multi-Dimensional_ **Tensors** with a wide range of linear algebra and statistical operations.
- 🔁 _Automatic Differentiation_ (**AutoGrad**) for tensors.
- ⚡ _GPU Acceleration_ via **CUDA** for high-performance computations.
- 🧱 A variety of neural network **components**, such as `FC` (fully connected), `BatchNorm`, and `Dropout` layers.
- 🌊 A _Declarative API_ for defining neural networks using the `stream` package.
- 💾 _Saving and Loading_ of model **weights** for later inference or continued training.

## Installation

Navigate to your project directory and clone the qeep repository:

```bash
git clone --branch v0.7.1 --depth 1 https://github.com/sahandsafizadeh/qeep
```

Ensure that you have [Go](https://go.dev/dl/) installed. Then, link the local qeep package to your project using _Go modules_:

```bash
go mod edit -require=github.com/sahandsafizadeh/qeep@v0.7.1
go mod edit -replace=github.com/sahandsafizadeh/qeep=./qeep
go mod tidy
```

This setup assumes that qeep is cloned into a local folder named `./qeep` relative to your project.

## Usage

Here is an example of training, saving, and testing a classification model on the _MNIST_ dataset:

```go
package main

import (
	"github.com/sahandsafizadeh/qeep/component/layers"
	"github.com/sahandsafizadeh/qeep/component/layers/activations"
	"github.com/sahandsafizadeh/qeep/component/losses"
	"github.com/sahandsafizadeh/qeep/component/metrics"
	"github.com/sahandsafizadeh/qeep/component/optimizers"
	"github.com/sahandsafizadeh/qeep/model"
	"github.com/sahandsafizadeh/qeep/model/stream"
	"github.com/sahandsafizadeh/qeep/tensor"
)

const (
	dev    = tensor.CPU
	epochs = 5
)

func prepareModel() (m *model.Model, err error) {
	input := stream.Input()

	x := stream.FC(&layers.FCConfig{Outputs: 256, Device: dev})(input)
	x = stream.BatchNorm(&layers.BatchNormConfig{Device: dev})(x)
	x = stream.Relu()(x)
	x = stream.Dropout(&layers.DropoutConfig{Rate: 0.2})(x)

	x = stream.FC(&layers.FCConfig{Outputs: 128, Device: dev})(x)
	x = stream.BatchNorm(&layers.BatchNormConfig{Device: dev})(x)
	x = stream.Relu()(x)
	x = stream.Dropout(&layers.DropoutConfig{Rate: 0.2})(x)

	x = stream.FC(&layers.FCConfig{Outputs: 10, Device: dev})(x)
	output := stream.Softmax(&activations.SoftmaxConfig{Dim: 1})(x)

	loss := losses.NewCE()

	optimizer, err := optimizers.NewAdam(nil)
	if err != nil {
		return m, err
	}

	return model.NewModel(input, output, &model.ModelConfig{
		Loss:      loss,
		Optimizer: optimizer,
	})
}

func run() (result map[string]float64, err error) {
	trainBatchGen, testBatchGen, err := prepareDataBatches()
	if err != nil {
		return result, err
	}

	mnistModel, err := prepareModel()
	if err != nil {
		return result, err
	}

	err = mnistModel.Fit(trainBatchGen, nil, &model.FitConfig{Epochs: epochs})
	if err != nil {
		return result, err
	}

	err = mnistModel.SaveWeights("mnist_model.qeep")
	if err != nil {
		return result, err
	}

	return mnistModel.Eval(testBatchGen, map[string]model.Metric{
		"Accuracy": metrics.NewAccuracy(&metrics.AccuracyConfig{
			OneHotMode: true,
		}),
	})
}
```

More working [examples](./examples) are provided. You can **download** each example's dataset and run it as follows:

```bash
cd ./qeep/examples/04-mnist/
go run .
```

## Running on GPU

### Prerequisites

1. An accessible _CUDA-capable_ GPU.
2. [CUDA Toolkit](https://developer.nvidia.com/cuda-downloads) installed.
3. A working _C_ toolchain like `gcc`.
4. _cgo_ enabled and configured ([setup guide](https://github.com/go101/go101/wiki/CGO-Environment-Setup)).

### Run with CUDA

Build the necessary CUDA libraries once:

```bash
cd ./qeep
make cuda
```

Now in your code, you can set your devices to `tensor.CUDA`.

Finally, run your program with the `cuda` build tag:

```bash
go run -tags=cuda .
```

## License

The qeep project is licensed under the MIT License. See the [LICENSE](./LICENSE) file for details.
