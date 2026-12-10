package layers

import (
	"fmt"

	"github.com/sahandsafizadeh/qeep/tensor"
)

type BatchNorm struct {
	Beta       tensor.Tensor
	Gamma      tensor.Tensor
	MovingMean tensor.Tensor
	MovingVar  tensor.Tensor

	momentum float64
	eps      float64
	device   tensor.Device
}

type BatchNormConfig struct {
	Momentum float64
	Eps      float64
	Device   tensor.Device
}

const (
	BatchNormDefaultMomentum = 0.99
	BatchNormDefaultEps      = 1e-3
)

// NewBatchNorm returns a BatchNorm layer,
// which maps its input x to Gamma * (x - mean) / sqrt(var + Eps) + Beta,
// where mean and var are computed separately for each element of the last dimension.
// A gradient tracked x is normalized by its own statistics, an untracked one by the moving ones.
func NewBatchNorm(conf *BatchNormConfig) (c *BatchNorm, err error) {
	conf, err = toValidBatchNormConfig(conf)
	if err != nil {
		return c, fmt.Errorf("BatchNorm config data validation failed: %w", err)
	}

	return &BatchNorm{
		momentum: conf.Momentum,
		eps:      conf.Eps,
		device:   conf.Device,
	}, nil
}

func (c *BatchNorm) Weights() []Weight {
	return []Weight{
		{
			Value:     &c.Beta,
			Device:    c.device,
			Trainable: true,
		},
		{
			Value:     &c.Gamma,
			Device:    c.device,
			Trainable: true,
		},
		{
			Value:     &c.MovingMean,
			Device:    c.device,
			Trainable: false, // not tracked
		},
		{
			Value:     &c.MovingVar,
			Device:    c.device,
			Trainable: false, // not tracked
		},
	}
}

func (c *BatchNorm) Forward(xs ...tensor.Tensor) (y tensor.Tensor, err error) {
	x, err := c.toValidInputs(xs)
	if err != nil {
		return y, fmt.Errorf("BatchNorm input data validation failed: %w", err)
	}

	err = c.initWeights(x)
	if err != nil {
		return y, fmt.Errorf("BatchNorm weight initialization failed: %w", err)
	}

	y, err = c.forward(x)
	if err != nil {
		return y, fmt.Errorf("BatchNorm forward failed: %w", err)
	}

	return y, nil
}

// Always normalizes based on the last dimension.
// If the input's shape is (..., F), then the core mean and variance will have (F) shape.
// Broadcasted mean and variance will normalize the whole tensor.
func (c *BatchNorm) forward(x tensor.Tensor) (y tensor.Tensor, err error) {

	var mean, _var tensor.Tensor

	/* ----- mean/var preparation ----- */

	if !x.GradientTracked() {
		mean = c.MovingMean
		_var = c.MovingVar
	} else {
		fx, err := flattenToNormDim(x)
		if err != nil {
			return y, err
		}

		mean, err = fx.MeanAlong(0)
		if err != nil {
			return y, err
		}

		_var, err = fx.VarAlong(0)
		if err != nil {
			return y, err
		}

		momentum := c.momentum
		movingMean := c.MovingMean
		movingVar := c.MovingVar

		mm1 := movingMean.Scale(momentum)
		mv1 := movingVar.Scale(momentum)
		mm2 := mean.Scale(1 - momentum)
		mv2 := _var.Scale(1 - momentum)

		c.MovingMean, err = mm1.Add(mm2)
		if err != nil {
			return y, err
		}

		c.MovingVar, err = mv1.Add(mv2)
		if err != nil {
			return y, err
		}
	}

	/* ----- normalization ----- */

	dev := _var.Device()
	dims := _var.Shape()

	epsilone, err := tensor.Full(dims, c.eps, &tensor.Config{Device: dev})
	if err != nil {
		return y, err
	}

	n, err := x.Sub(mean)
	if err != nil {
		return y, err
	}

	d, err := _var.Add(epsilone)
	if err != nil {
		return y, err
	}

	d = d.Pow(0.5)

	y, err = n.Div(d)
	if err != nil {
		return y, err
	}

	y, err = y.Mul(c.Gamma)
	if err != nil {
		return y, err
	}

	y, err = y.Add(c.Beta)
	if err != nil {
		return y, err
	}

	return y, nil
}

func (c *BatchNorm) initWeights(x tensor.Tensor) (err error) {
	shape := x.Shape()
	features := shape[len(shape)-1]

	if c.Beta == nil {
		c.Beta, err = tensor.Full([]int{features}, 0., &tensor.Config{
			Device:    c.device,
			GradTrack: true,
		})
		if err != nil {
			return err
		}
	}

	if c.Gamma == nil {
		c.Gamma, err = tensor.Full([]int{features}, 1., &tensor.Config{
			Device:    c.device,
			GradTrack: true,
		})
		if err != nil {
			return err
		}
	}

	if c.MovingMean == nil {
		c.MovingMean, err = tensor.Full([]int{features}, 0., &tensor.Config{
			Device:    c.device,
			GradTrack: false,
		})
		if err != nil {
			return err
		}
	}

	if c.MovingVar == nil {
		c.MovingVar, err = tensor.Full([]int{features}, 1., &tensor.Config{
			Device:    c.device,
			GradTrack: false,
		})
		if err != nil {
			return err
		}
	}

	return nil
}

func flattenToNormDim(x tensor.Tensor) (y tensor.Tensor, err error) {
	dims := x.Shape()
	ndim := len(dims) - 1 // normalization dim

	flattened := 1
	for i := range ndim {
		flattened *= dims[i]
	}

	y, err = x.Reshape([]int{flattened, dims[ndim]})
	if err != nil {
		return y, err
	}

	return y, nil
}

/* ----- helpers ----- */

func (c *BatchNorm) toValidInputs(xs []tensor.Tensor) (x tensor.Tensor, err error) {
	if len(xs) != 1 {
		return x, fmt.Errorf("expected exactly one input tensor: got (%d)", len(xs))
	}

	x = xs[0]

	shape := x.Shape()

	if len(shape) < 2 {
		return x, fmt.Errorf("expected input tensor to have at least two dimensions (batch, ..., feature): got (%d)", len(shape))
	}

	return x, nil
}

func toValidBatchNormConfig(iconf *BatchNormConfig) (conf *BatchNormConfig, err error) {
	if iconf == nil {
		iconf = &BatchNormConfig{
			Momentum: BatchNormDefaultMomentum,
			Eps:      BatchNormDefaultEps,
			Device:   tensor.CPU,
		}
	}

	conf = new(BatchNormConfig)
	*conf = *iconf

	if conf.Momentum == 0. {
		conf.Momentum = BatchNormDefaultMomentum
	}
	if conf.Eps == 0. {
		conf.Eps = BatchNormDefaultEps
	}
	if conf.Device == 0 {
		conf.Device = tensor.CPU
	}

	if conf.Momentum < 0 {
		return conf, fmt.Errorf("expected 'Momentum' to be positive: got (%f)", conf.Momentum)
	}

	if conf.Eps < 0 {
		return conf, fmt.Errorf("expected 'Eps' to be positive: got (%f)", conf.Eps)
	}

	return conf, nil
}
