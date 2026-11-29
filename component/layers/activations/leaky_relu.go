package activations

import (
	"fmt"

	"github.com/sahandsafizadeh/qeep/tensor"
)

type LeakyRelu struct {
	m float64
}

// LeakyReluConfig configures the LeakyRelu activation:
// every element x is mapped to x if x >= 0, and to M * x otherwise.
type LeakyReluConfig struct {
	M float64
}

const LeakyReluDefaultM = 0.01

// NewLeakyRelu returns a LeakyRelu activation. A nil conf selects the defaults.
func NewLeakyRelu(conf *LeakyReluConfig) *LeakyRelu {
	conf = toValidLeakyReluConfig(conf)

	return &LeakyRelu{
		m: conf.M,
	}
}

func (c *LeakyRelu) Forward(xs ...tensor.Tensor) (y tensor.Tensor, err error) {
	x, err := c.toValidInputs(xs)
	if err != nil {
		return y, fmt.Errorf("LeakyRelu input data validation failed: %w", err)
	}

	y, err = c.forward(x)
	if err != nil {
		return y, fmt.Errorf("LeakyRelu forward failed: %w", err)
	}

	return y, nil
}

func (c *LeakyRelu) forward(x tensor.Tensor) (y tensor.Tensor, err error) {
	_0, err := c.toUntrackedFull(x, 0)
	if err != nil {
		return y, err
	}

	s1, err := _0.ElMax(x)
	if err != nil {
		return y, err
	}

	s2, err := _0.ElMin(x)
	if err != nil {
		return y, err
	}

	s2 = s2.Scale(c.m)

	return s1.Add(s2)
}

/* ----- helpers ----- */

func (c *LeakyRelu) toValidInputs(xs []tensor.Tensor) (x tensor.Tensor, err error) {
	if len(xs) != 1 {
		return x, fmt.Errorf("expected exactly one input tensor: got (%d)", len(xs))
	}

	x = xs[0]

	return x, nil
}

func (c *LeakyRelu) toUntrackedFull(x tensor.Tensor, value float64) (y tensor.Tensor, err error) {
	dev := x.Device()
	dims := x.Shape()

	return tensor.Full(dims, value, &tensor.Config{
		Device:    dev,
		GradTrack: false,
	})
}

func toValidLeakyReluConfig(iconf *LeakyReluConfig) *LeakyReluConfig {
	if iconf == nil {
		iconf = &LeakyReluConfig{
			M: LeakyReluDefaultM,
		}
	}

	conf := new(LeakyReluConfig)
	*conf = *iconf

	return conf
}
