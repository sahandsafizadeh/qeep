package layers

import "github.com/sahandsafizadeh/qeep/tensor"

type Initializer interface {
	Init(shape []int, device tensor.Device) (tensor.Tensor, error)
}

type Weight struct {
	Value     *tensor.Tensor
	Device    tensor.Device
	Trainable bool
}
