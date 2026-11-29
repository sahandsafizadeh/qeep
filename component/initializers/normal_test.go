package initializers_test

import (
	"slices"
	"testing"

	"github.com/sahandsafizadeh/qeep/component/initializers"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestNormal(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("NewNormal(nil) | Init([32,32]) | returns gradient-tracked [32,32] tensor on the given device", func(t *testing.T) {
			c, err := initializers.NewNormal(nil)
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

		t.Run("NewNormal(nil) | Init([2^20]) | returns gradient-tracked [2^20] tensor on the given device", func(t *testing.T) {
			n := 1 << 20

			c, err := initializers.NewNormal(nil)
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

		t.Run("NewNormal(&NormalConfig{StdDev: 0}) | returns error: non-positive StdDev", func(t *testing.T) {
			_, err := initializers.NewNormal(&initializers.NormalConfig{StdDev: 0.})
			if err == nil {
				t.Fatal("expected error because of non-positive 'StdDev'")
			} else if err.Error() != "Normal config data validation failed: expected 'StdDev' to be positive: got (0.000000)" {
				t.Fatal("unexpected error message returned")
			}
		})

		t.Run("NewNormal(&NormalConfig{StdDev: -1}) | returns error: non-positive StdDev", func(t *testing.T) {
			_, err := initializers.NewNormal(&initializers.NormalConfig{StdDev: -1.})
			if err == nil {
				t.Fatal("expected error because of non-positive 'StdDev'")
			} else if err.Error() != "Normal config data validation failed: expected 'StdDev' to be positive: got (-1.000000)" {
				t.Fatal("unexpected error message returned")
			}
		})
	})
}
