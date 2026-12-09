package main

import (
	"fmt"
	"log"

	"github.com/sahandsafizadeh/qeep/component/layers"
	"github.com/sahandsafizadeh/qeep/component/layers/activations"
	"github.com/sahandsafizadeh/qeep/component/losses"
	"github.com/sahandsafizadeh/qeep/component/metrics"
	"github.com/sahandsafizadeh/qeep/component/optimizers"
	"github.com/sahandsafizadeh/qeep/model"
	"github.com/sahandsafizadeh/qeep/model/batchgens"
	"github.com/sahandsafizadeh/qeep/model/stream"
	"github.com/sahandsafizadeh/qeep/tensor"
)

const (
	/*
		Download CIFAR-10 dataset in CSV format from Kaggle: https://www.kaggle.com/datasets/fedesoriano/cifar10-python-in-csv
		unzip train.csv.zip
		unzip test.csv.zip
	*/
	trainFileAddress = "train.csv"
	testFileAddress  = "test.csv"
	validDataRatio   = 0.1
)

const (
	modelFileAddress = "cifar_model.qeep"
	dev              = tensor.CUDA
)

const (
	batchSize = 128
	epochs    = 10
)

func main() {
	result, err := run()
	if err != nil {
		log.Fatal(err)
	}

	for m, r := range result {
		fmt.Printf("%s: %.2f\n", m, r)
	}

	// Best Accuracy: expected to be 0.50
}

func run() (result map[string]float64, err error) {
	trainBatchGen, validBatchGen, testBatchGen, err := prepareDataBatches()
	if err != nil {
		return result, err
	}

	err = train(trainBatchGen, validBatchGen)
	if err != nil {
		return result, err
	}

	result, err = infer(testBatchGen)
	if err != nil {
		return result, err
	}

	return result, nil
}

func train(trainBatchGen, validBatchGen model.BatchGenerator) (err error) {
	cifarModel, err := prepareModel()
	if err != nil {
		return err
	}

	err = cifarModel.Fit(trainBatchGen, validBatchGen, &model.FitConfig{
		Epochs: epochs,
		Metrics: map[string]model.Metric{
			"Accuracy": metrics.NewAccuracy(&metrics.AccuracyConfig{
				OneHotMode: true,
			}),
		},
	})
	if err != nil {
		return err
	}

	err = cifarModel.SaveWeights(modelFileAddress)
	if err != nil {
		return err
	}

	return nil
}

func infer(testBatchGen model.BatchGenerator) (result map[string]float64, err error) {
	cifarModel, err := prepareModel()
	if err != nil {
		return result, err
	}

	err = cifarModel.LoadWeights(modelFileAddress)
	if err != nil {
		return result, err
	}

	result, err = cifarModel.Eval(testBatchGen, map[string]model.Metric{
		"Accuracy": metrics.NewAccuracy(&metrics.AccuracyConfig{
			OneHotMode: true,
		}),
	})
	if err != nil {
		return result, err
	}

	return result, nil
}

/* ----- model preparation ----- */

func prepareModel() (m *model.Model, err error) {
	input := stream.Input()

	x := stream.FC(&layers.FCConfig{Outputs: 512, Device: dev})(input)
	x = stream.BatchNorm(&layers.BatchNormConfig{Device: dev})(x)
	x = stream.Relu()(x)
	x = stream.Dropout(&layers.DropoutConfig{Rate: 0.3})(x)

	for range 4 {
		res := x
		x = stream.FC(&layers.FCConfig{Outputs: 512, Device: dev})(x)
		x = stream.BatchNorm(&layers.BatchNormConfig{Device: dev})(x)
		x = stream.Relu()(x)
		x = stream.Dropout(&layers.DropoutConfig{Rate: 0.3})(x)
		x = stream.Add()(x, res) // skip-connection
	}

	x = stream.FC(&layers.FCConfig{Outputs: 256, Device: dev})(x)
	x = stream.BatchNorm(&layers.BatchNormConfig{Device: dev})(x)
	x = stream.Relu()(x)
	x = stream.Dropout(&layers.DropoutConfig{Rate: 0.2})(x)

	x = stream.FC(&layers.FCConfig{Outputs: 128, Device: dev})(x)
	x = stream.BatchNorm(&layers.BatchNormConfig{Device: dev})(x)
	x = stream.Relu()(x)
	x = stream.Dropout(&layers.DropoutConfig{Rate: 0.2})(x)

	x = stream.FC(&layers.FCConfig{Outputs: 10, Device: dev})(x)
	output := stream.Softmax(&activations.SoftmaxConfig{Dim: 1})(x)

	/* -------------------- */

	loss := losses.NewCE()

	optimizer, err := optimizers.NewAdamW(&optimizers.AdamWConfig{WeightDecay: 1e-4})
	if err != nil {
		return m, err
	}

	m, err = model.NewModel(input, output, &model.ModelConfig{
		Loss:      loss,
		Optimizer: optimizer,
	})
	if err != nil {
		return m, err
	}

	return m, nil
}

/* ----- data preparation ----- */

func prepareDataBatches() (trainBatchGen, validBatchGen, testBatchGen model.BatchGenerator, err error) {
	data, err := prepareData()
	if err != nil {
		return trainBatchGen, validBatchGen, testBatchGen, err
	}

	preprocessData(data)

	trainBatchGen, err = batchgens.NewSimple(data.xTrain, data.yTrain, &batchgens.SimpleConfig{
		BatchSize: batchSize,
		Shuffle:   true,
		Device:    dev,
	})
	if err != nil {
		return trainBatchGen, validBatchGen, testBatchGen, err
	}

	validBatchGen, err = batchgens.NewSimple(data.xValid, data.yValid, &batchgens.SimpleConfig{
		BatchSize: batchSize,
		Shuffle:   false,
		Device:    dev,
	})
	if err != nil {
		return trainBatchGen, validBatchGen, testBatchGen, err
	}

	testBatchGen, err = batchgens.NewSimple(data.xTest, data.yTest, &batchgens.SimpleConfig{
		BatchSize: batchSize,
		Shuffle:   false,
		Device:    dev,
	})
	if err != nil {
		return trainBatchGen, validBatchGen, testBatchGen, err
	}

	return trainBatchGen, validBatchGen, testBatchGen, nil
}
