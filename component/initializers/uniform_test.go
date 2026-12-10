package initializers_test

import (
	"slices"
	"testing"

	"github.com/sahandsafizadeh/qeep/component/initializers"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestUniform(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewUniform(nil) | Init([32,32]) | returns gradient-tracked [32,32] tensor on the given device", func(t *testing.T) {
			c, err := initializers.NewUniform(nil)
			if err != nil {
				t.Fatal(err)
			}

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

		t.Run("NewUniform(nil) | Init([2^20]) | returns gradient-tracked [2^20] tensor on the given device", func(t *testing.T) {
			n := 1 << 20

			c, err := initializers.NewUniform(nil)
			if err != nil {
				t.Fatal(err)
			}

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

		// ============================== validations ==============================

		t.Run("NewUniform(&UniformConfig{Lower: 1, Upper: 1}) | returns error: Lower not less than Upper (equal)", func(t *testing.T) {
			_, err := initializers.NewUniform(&initializers.UniformConfig{
				Lower: 1.,
				Upper: 1.,
			})
			if err == nil {
				t.Fatal("expected error because of 'Lower' not being less than 'Upper'")
			} else if err.Error() != "Uniform config data validation failed: expected 'Lower' to be less than 'Upper': (1.000000) >= (1.000000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewUniform(&UniformConfig{Lower: 1.5, Upper: 1}) | returns error: Lower not less than Upper (greater)", func(t *testing.T) {
			_, err := initializers.NewUniform(&initializers.UniformConfig{
				Lower: 1.5,
				Upper: 1.,
			})
			if err == nil {
				t.Fatal("expected error because of 'Lower' not being less than 'Upper'")
			} else if err.Error() != "Uniform config data validation failed: expected 'Lower' to be less than 'Upper': (1.500000) >= (1.000000)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}
