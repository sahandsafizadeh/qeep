// The model package provides a framework that allows deep neural networks to be defined in a declarative manner and then trained and evaluated effectively.
// It does this by connecting everything that already exists in the component and tensor trees using a contract-based approach.
//
// By design:
//   - A Model stores and mutates its internal state independently of its layers; therefore, using it concurrently is not safe.
//   - Contracts are basically interfaces: their behavior is validated, but nil values are not. Passing a nil interface is a developer error and may panic.
package model

import (
	"fmt"
	"os"

	"github.com/sahandsafizadeh/qeep/component/layers"
	"github.com/sahandsafizadeh/qeep/internal/queue"
	"github.com/sahandsafizadeh/qeep/model/internal/contract"
	"github.com/sahandsafizadeh/qeep/model/internal/logger"
	"github.com/sahandsafizadeh/qeep/model/internal/node"
	"github.com/sahandsafizadeh/qeep/model/internal/persist"
	"github.com/sahandsafizadeh/qeep/model/stream"
	"github.com/sahandsafizadeh/qeep/tensor"
)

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

// Model is a neural network defined by a topology of streams, which can be trained, evaluated, and used for prediction.
type Model struct {
	inputs    []*node.Node
	output    *node.Node
	loss      Loss
	optimizer Optimizer
}

type ModelConfig struct {
	Loss      Loss
	Optimizer Optimizer
}

type FitConfig struct {
	Epochs  int
	Metrics map[string]Metric
}

// NewModel returns a single-input Model.
// conf supplies the Loss and Optimizer used for training.
func NewModel(input *stream.Stream, output *stream.Stream, conf *ModelConfig) (m *Model, err error) {
	return NewMultiInputModel([]*stream.Stream{input}, output, conf)
}

// NewMultiInputModel returns a Model with one or more inputs.
// conf supplies the Loss and Optimizer used for training.
func NewMultiInputModel(inputs []*stream.Stream, output *stream.Stream, conf *ModelConfig) (m *Model, err error) {
	m, err = newMultiInputModel(inputs, output, conf)
	if err != nil {
		return m, fmt.Errorf("Model initialization failed: %w", err)
	}

	return m, nil
}

// Predict runs a forward pass without gradient tracking and returns the model output.
func (m *Model) Predict(xs []tensor.Tensor) (yp tensor.Tensor, err error) {
	yp, err = m.predict(xs)
	if err != nil {
		return yp, fmt.Errorf("Predict operation failed: %w", err)
	}

	return yp, nil
}

// Eval runs a forward pass without gradient tracking over all batches from batchGen and aggregates the given metrics.
func (m *Model) Eval(batchGen BatchGenerator, metrics map[string]Metric) (result map[string]float64, err error) {
	result, err = m.eval(batchGen, metrics)
	if err != nil {
		return result, fmt.Errorf("Eval operation failed: %w", err)
	}

	return result, nil
}

// Fit trains the model for conf.Epochs using trainBatchGen.
// If validBatchGen is given, conf.Metrics are evaluated on it after each epoch.
func (m *Model) Fit(
	trainBatchGen BatchGenerator,
	validBatchGen BatchGenerator,
	conf *FitConfig,
) (err error) {
	err = m.validateFitConfig(conf)
	if err != nil {
		return fmt.Errorf("Fit config data validation failed: %w", err)
	}

	err = m.fit(trainBatchGen, validBatchGen, conf)
	if err != nil {
		return fmt.Errorf("Fit operation failed: %w", err)
	}

	return nil
}

// todo: add docs
// SaveWeights writes every weight of the model to a single archive at path (conventionally with the .qeep extension).
// Weights are lazily initialized; therefore, the model must have run Predict or Fit at least once.
func (m *Model) SaveWeights(path string) (err error) {
	err = m.saveWeights(path)
	if err != nil {
		return fmt.Errorf("SaveWeights operation failed: %w", err)
	}

	return nil
}

// todo: add docs
// LoadWeights replaces the model's weights with those written by Save to path.
// The model must be built by the same source as the saved one, since weights are matched by topology.
// Each weight is restored on the device its layer was configured with.
// If loading fails midway, weights restored so far are kept.
func (m *Model) LoadWeights(path string) (err error) {
	err = m.loadWeights(path)
	if err != nil {
		return fmt.Errorf("LoadWeights operation failed: %w", err)
	}

	return nil
}

/* ----- implementation ----- */

func newMultiInputModel(inputs []*stream.Stream, output *stream.Stream, conf *ModelConfig) (m *Model, err error) {
	err = validateModelConfig(conf)
	if err != nil {
		return m, err
	}

	err = validateModelStreams(inputs, output)
	if err != nil {
		return m, err
	}

	inputNodes := make([]*node.Node, len(inputs))
	for i, input := range inputs {
		inputNodes[i] = input.Cursor().(*node.Node)
	}

	outputNode := output.Cursor().(*node.Node)

	return &Model{
		inputs:    inputNodes,
		output:    outputNode,
		loss:      conf.Loss,
		optimizer: conf.Optimizer,
	}, nil
}

func (m *Model) predict(xs []tensor.Tensor) (yp tensor.Tensor, err error) {
	err = m.disableGrad()
	if err != nil {
		return yp, err
	}

	return m.feed(xs)
}

func (m *Model) eval(batchGen BatchGenerator, metrics map[string]Metric) (result map[string]float64, err error) {
	for batchGen.Reset(); batchGen.HasNext(); {
		xs, yt, err := batchGen.NextBatch()
		if err != nil {
			return result, err
		}

		yp, err := m.predict(xs)
		if err != nil {
			return result, err
		}

		for _, metric := range metrics {
			err = metric.Accumulate(yp, yt)
			if err != nil {
				return result, err
			}
		}
	}

	result = make(map[string]float64)
	for key, metric := range metrics {
		result[key] = metric.Result()
	}

	return result, nil
}

func (m *Model) fit(
	trainBatchGen BatchGenerator,
	validBatchGen BatchGenerator,
	conf *FitConfig,
) (err error) {
	epochLogger, err := logger.NewEpochLogger(conf.Epochs, trainBatchGen.Count())
	if err != nil {
		return err
	}

	for range conf.Epochs {
		epochLogger.StartNextEpoch()

		var epochLoss float64
		var validResult map[string]float64

		for trainBatchGen.Reset(); trainBatchGen.HasNext(); {
			xs, yt, err := trainBatchGen.NextBatch()
			if err != nil {
				return err
			}

			loss, err := m.trainStep(xs, yt)
			if err != nil {
				return err
			}

			epochLoss += loss
			epochLogger.ProgressBatch()
		}

		if validBatchGen != nil {
			validResult, err = m.eval(validBatchGen, conf.Metrics)
			if err != nil {
				return err
			}
		}

		epochLogger.FinishEpoch(epochLoss, validResult)
	}

	return nil
}

func (m *Model) seed(xs []tensor.Tensor) (err error) {
	err = m.validateSeedInputs(xs)
	if err != nil {
		return err
	}

	for i, n := range m.inputs {
		inputl := n.Layer().(*layers.Input)
		inputl.SeedFunc = func() tensor.Tensor { return xs[i] }
	}

	return nil
}

func (m *Model) feed(xs []tensor.Tensor) (yp tensor.Tensor, err error) {
	err = m.seed(xs)
	if err != nil {
		return yp, err
	}

	err = m.forward()
	if err != nil {
		return yp, err
	}

	return m.output.Result(), nil
}

func (m *Model) trainStep(xs []tensor.Tensor, yt tensor.Tensor) (l float64, err error) {
	err = m.enableGrad()
	if err != nil {
		return l, err
	}

	yp, err := m.feed(xs)
	if err != nil {
		return l, err
	}

	loss, err := m.loss.Compute(yp, yt)
	if err != nil {
		return l, err
	}

	err = tensor.BackPropagate(loss)
	if err != nil {
		return l, err
	}

	err = m.optimize()
	if err != nil {
		return l, err
	}

	l, err = loss.At()
	if err != nil {
		return l, err
	}

	return l, nil
}

func (m *Model) saveWeights(path string) (err error) {
	dir, err := os.MkdirTemp("", "qeep-model-save-*")
	if err != nil {
		return err
	}

	defer func() { _ = os.RemoveAll(dir) }()

	err = m.save(dir)
	if err != nil {
		return err
	}

	err = persist.Archive(dir, path)
	if err != nil {
		return err
	}

	return nil
}

func (m *Model) loadWeights(path string) (err error) {
	dir, err := os.MkdirTemp("", "qeep-model-load-*")
	if err != nil {
		return err
	}

	defer func() { _ = os.RemoveAll(dir) }()

	err = persist.Extract(path, dir)
	if err != nil {
		return err
	}

	err = m.load(dir)
	if err != nil {
		return err
	}

	return nil
}

/* ----- traverse ----- */

func (m *Model) forward() (err error) {
	return traverse(m.inputs, func(n *node.Node) error {
		return n.Forward()
	})
}

func (m *Model) optimize() (err error) {
	return traverse(m.inputs, func(n *node.Node) error {
		return n.Optimize(m.optimizer)
	})
}

func (m *Model) disableGrad() (err error) {
	return traverse(m.inputs, func(n *node.Node) error {
		return n.DisableGrad()
	})
}

func (m *Model) enableGrad() (err error) {
	return traverse(m.inputs, func(n *node.Node) error {
		return n.EnableGrad()
	})
}

func (m *Model) save(dir string) (err error) {
	id := 0
	return traverse(m.inputs, func(n *node.Node) error {
		id++
		return n.Save(dir, id)
	})
}

func (m *Model) load(dir string) (err error) {
	id := 0
	return traverse(m.inputs, func(n *node.Node) error {
		id++
		return n.Load(dir, id)
	})
}

func traverse(roots []*node.Node, applyFunc func(*node.Node) error) (err error) {
	unconsumed := prepareTraverseStates(roots)

	q := queue.NewQueue[*node.Node]()
	q.Enqueue(roots...)

	for !q.IsEmpty() {
		pn := q.Dequeue()

		err = applyFunc(pn)
		if err != nil {
			return fmt.Errorf("(Layer %d): %w", pn.NLayer(), err)
		}

		for _, cn := range pn.Children() {
			unconsumed[cn]--
			if unconsumed[cn] == 0 {
				q.Enqueue(cn)
			}
		}
	}

	return nil
}

func prepareTraverseStates(roots []*node.Node) map[*node.Node]int {
	states := make(map[*node.Node]int)

	q := queue.NewQueue[*node.Node]()
	q.Enqueue(roots...)

	for !q.IsEmpty() {
		pn := q.Dequeue()
		for _, cn := range pn.Children() {
			if _, seen := states[cn]; !seen {
				states[cn] = len(cn.Parents())
				q.Enqueue(cn)
			}
		}
	}

	return states
}

/* ----- validation ----- */

func (m *Model) validateSeedInputs(xs []tensor.Tensor) (err error) {
	if len(xs) != len(m.inputs) {
		return fmt.Errorf("expected exactly (%d) input tensors: got (%d)", len(m.inputs), len(xs))
	}

	return nil
}

func (m *Model) validateFitConfig(conf *FitConfig) (err error) {
	if conf == nil {
		return fmt.Errorf("expected config not to be nil")
	}

	if conf.Epochs <= 0 {
		return fmt.Errorf("expected 'Epochs' to be positive: got (%d)", conf.Epochs)
	}

	return nil
}

func validateModelConfig(conf *ModelConfig) (err error) {
	if conf == nil {
		return fmt.Errorf("expected config not to be nil")
	}

	return nil
}

func validateModelStreams(inputs []*stream.Stream, output *stream.Stream) (err error) {
	if len(inputs) == 0 {
		return fmt.Errorf("expected to have at least one input stream")
	}

	for i, input := range inputs {
		if input == nil {
			return fmt.Errorf("expected input stream at position (%d) not to be nil", i)
		}

		n, ok := input.Cursor().(*node.Node)
		if !ok || n == nil {
			return fmt.Errorf("expected input stream at position (%d) to be proparely initialized", i)
		}

		_, ok = n.Layer().(*layers.Input)
		if !ok {
			return fmt.Errorf("expected input stream at position (%d) to contain layer of type 'Input'", i)
		}
	}

	if output == nil {
		return fmt.Errorf("expected output stream not to be nil")
	}

	n, ok := output.Cursor().(*node.Node)
	if !ok || n == nil {
		return fmt.Errorf("expected output stream to be proparely initialized")
	}

	err = output.Error()
	if err != nil {
		return err
	}

	return nil
}
