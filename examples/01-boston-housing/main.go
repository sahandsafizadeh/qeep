package main

import (
	"fmt"
	"log"

	"github.com/sahandsafizadeh/qeep/component/layers"
	"github.com/sahandsafizadeh/qeep/component/losses"
	"github.com/sahandsafizadeh/qeep/component/metrics"
	"github.com/sahandsafizadeh/qeep/component/optimizers"
	"github.com/sahandsafizadeh/qeep/model"
	"github.com/sahandsafizadeh/qeep/model/batchgens"
	"github.com/sahandsafizadeh/qeep/model/stream"
	"github.com/sahandsafizadeh/qeep/tensor"
)

const (
	// https://archive.ics.uci.edu/ml/machine-learning-databases/housing/housing.data
	dataFileAddress = "data.csv"
	validDataRatio  = 0.1
	testDataRatio   = 0.2
)

const (
	dev = tensor.CPU
)

const (
	batchSize = 32
	epochs    = 500
)

func main() {
	result, err := run()
	if err != nil {
		log.Fatal(err)
	}

	for m, r := range result {
		fmt.Printf("%s: %.2f\n", m, r)
	}

	// Best Mean Squared Error (MSE): 6.98
}

func run() (result map[string]float64, err error) {
	trainBatchGen, validBatchGen, testBatchGen, err := prepareData()
	if err != nil {
		return result, err
	}

	bhmodel, err := prepareModel()
	if err != nil {
		return result, err
	}

	err = bhmodel.Fit(trainBatchGen, validBatchGen, &model.FitConfig{
		Epochs: epochs,
		Metrics: map[string]model.Metric{
			"MSE": metrics.NewMSE(),
		},
	})
	if err != nil {
		return result, err
	}

	result, err = bhmodel.Eval(testBatchGen, map[string]model.Metric{
		"Mean Squared Error (MSE)": metrics.NewMSE(),
	})
	if err != nil {
		return result, err
	}

	return result, nil
}

/* ----- model preparation ----- */

func prepareModel() (m *model.Model, err error) {
	input := stream.Input()

	x := stream.FC(&layers.FCConfig{Outputs: 64, Device: dev})(input)
	x = stream.Relu()(x)
	x = stream.Dropout(&layers.DropoutConfig{Rate: 0.2})(x)

	x = stream.FC(&layers.FCConfig{Outputs: 32, Device: dev})(x)
	x = stream.Relu()(x)
	x = stream.Dropout(&layers.DropoutConfig{Rate: 0.2})(x)

	output := stream.FC(&layers.FCConfig{Outputs: 1, Device: dev})(x)

	/* -------------------- */

	loss := losses.NewMSE()

	optimizer, err := optimizers.NewAdamW(nil)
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

func prepareData() (trainBatchGen, validBatchGen, testBatchGen model.BatchGenerator, err error) {
	x, y, err := loadData()
	if err != nil {
		return trainBatchGen, validBatchGen, testBatchGen, err
	}

	data := splitData(x, y)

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
