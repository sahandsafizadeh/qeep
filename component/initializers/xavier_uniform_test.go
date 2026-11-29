package initializers_test

import (
	"slices"
	"testing"

	"github.com/sahandsafizadeh/qeep/component/initializers"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestXavierUniform(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewXavierUniform(&XavierUniformConfig{FanIn: 16, FanOut: 4}) | Init([32,32]) | returns gradient-tracked [32,32] tensor on the given device", func(t *testing.T) {
			c, err := initializers.NewXavierUniform(&initializers.XavierUniformConfig{
				FanIn:  16,
				FanOut: 4,
			})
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

		t.Run("NewXavierUniform(&XavierUniformConfig{FanIn: 16, FanOut: 4}) | Init([2^20]) | returns gradient-tracked [2^20] tensor on the given device", func(t *testing.T) {
			n := 1 << 20

			c, err := initializers.NewXavierUniform(&initializers.XavierUniformConfig{
				FanIn:  16,
				FanOut: 4,
			})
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

		t.Run("NewXavierUniform(nil) | returns error: nil config", func(t *testing.T) {
			_, err := initializers.NewXavierUniform(nil)
			if err == nil {
				t.Fatal("expected error because of nil input config")
			} else if err.Error() != "XavierUniform config data validation failed: expected config not to be nil" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewXavierUniform(&XavierUniformConfig{FanIn: 0, FanOut: 1}) | returns error: non-positive FanIn", func(t *testing.T) {
			_, err := initializers.NewXavierUniform(&initializers.XavierUniformConfig{
				FanIn:  0,
				FanOut: 1,
			})
			if err == nil {
				t.Fatal("expected error because of non-positive 'FanIn'")
			} else if err.Error() != "XavierUniform config data validation failed: expected 'FanIn' to be positive: got (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewXavierUniform(&XavierUniformConfig{FanIn: -1, FanOut: 1}) | returns error: non-positive FanIn", func(t *testing.T) {
			_, err := initializers.NewXavierUniform(&initializers.XavierUniformConfig{
				FanIn:  -1,
				FanOut: 1,
			})
			if err == nil {
				t.Fatal("expected error because of non-positive 'FanIn'")
			} else if err.Error() != "XavierUniform config data validation failed: expected 'FanIn' to be positive: got (-1)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewXavierUniform(&XavierUniformConfig{FanIn: 1, FanOut: 0}) | returns error: non-positive FanOut", func(t *testing.T) {
			_, err := initializers.NewXavierUniform(&initializers.XavierUniformConfig{
				FanIn:  1,
				FanOut: 0,
			})
			if err == nil {
				t.Fatal("expected error because of non-positive 'FanOut'")
			} else if err.Error() != "XavierUniform config data validation failed: expected 'FanOut' to be positive: got (0)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewXavierUniform(&XavierUniformConfig{FanIn: 1, FanOut: -1}) | returns error: non-positive FanOut", func(t *testing.T) {
			_, err := initializers.NewXavierUniform(&initializers.XavierUniformConfig{
				FanIn:  1,
				FanOut: -1,
			})
			if err == nil {
				t.Fatal("expected error because of non-positive 'FanOut'")
			} else if err.Error() != "XavierUniform config data validation failed: expected 'FanOut' to be positive: got (-1)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}
