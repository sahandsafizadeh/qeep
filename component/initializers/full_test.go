package initializers_test

import (
	"slices"
	"testing"

	"github.com/sahandsafizadeh/qeep/component/initializers"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestFull(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewFull(nil) | Init([1,1]) | returns [[0]]", func(t *testing.T) {
			c := initializers.NewFull(nil)

			y, err := c.Init([]int{1, 1}, dev)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{1, 1}, 0., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewFull(&FullConfig{}) | Init([1,1]) | returns [[0]]", func(t *testing.T) {
			c := initializers.NewFull(&initializers.FullConfig{})

			y, err := c.Init([]int{1, 1}, dev)
			if err != nil {
				t.Fatal(err)
			}

			h, err := tensor.Full([]int{1, 1}, 0., &tensor.Config{Device: dev})
			if err != nil {
				t.Fatal(err)
			}

			if eq, err := y.Equals(h); err != nil {
				t.Fatal(err)
			} else if !eq {
				t.Fatal("expected tensors to be equal")
			}
		})

		t.Run("NewFull(&FullConfig{Value: 5}) | Init([32,32]) | returns gradient-tracked [32,32] tensor on the given device", func(t *testing.T) {
			c := initializers.NewFull(&initializers.FullConfig{Value: 5.})

			y, err := c.Init([]int{32, 32}, dev)
			if err != nil {
				t.Fatal(err)
			}

			h := []int{32, 32}

			if shape := y.Shape(); !slices.Equal(shape, h) {
				t.Fatalf("expected tensor to have shape %v, got %v", h, shape)
			}
			if d := y.Device(); d != dev {
				t.Fatalf("expected tensor's device to be (%s), got (%s)", dev, d)
			}
			if !y.GradientTracked() {
				t.Fatal("expected tensor's gradient to be tracked")
			}
		})

		// ============================== extra functionalities ==============================

		t.Run("NewFull(&FullConfig{Value: 5}) | Init([2^20]) | returns gradient-tracked [2^20] tensor on the given device", func(t *testing.T) {
			n := 1 << 20

			c := initializers.NewFull(&initializers.FullConfig{Value: 4.})

			y, err := c.Init([]int{n}, dev)
			if err != nil {
				t.Fatal(err)
			}

			h := []int{n}

			if shape := y.Shape(); !slices.Equal(shape, h) {
				t.Fatalf("expected tensor to have shape %v, got %v", h, shape)
			}
			if d := y.Device(); d != dev {
				t.Fatalf("expected tensor's device to be (%s), got (%s)", dev, d)
			}
			if !y.GradientTracked() {
				t.Fatal("expected tensor's gradient to be tracked")
			}
		})
	})
}
