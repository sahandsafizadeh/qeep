package stream_test

import (
	"slices"
	"testing"

	"github.com/sahandsafizadeh/qeep/component/layers"
	"github.com/sahandsafizadeh/qeep/component/layers/activations"
	"github.com/sahandsafizadeh/qeep/model/internal/node"
	"github.com/sahandsafizadeh/qeep/model/stream"
	"github.com/sahandsafizadeh/qeep/tensor"
)

func TestStream(t *testing.T) {
	tensor.RunTestLogicOnDevices(func(dev tensor.Device) {

		// ============================== main functionalities ==============================

		t.Run("two-branch Input→FC→Tanh→FC and Input→FC merged by Add, then Concat of Add and both branches stream | Error() on every node | returns no error", func(t *testing.T) {
			input1 := stream.Input()
			fc1 := stream.FC(&layers.FCConfig{Outputs: 4})(input1)
			tanh := stream.Tanh()(fc1)
			fc2 := stream.FC(&layers.FCConfig{Outputs: 2})(tanh)
			input2 := stream.Input()
			fc3 := stream.FC(&layers.FCConfig{Outputs: 2})(input2)
			add := stream.Add()(fc2, fc3)
			concat := stream.Concat(&layers.ConcatConfig{Dim: 1})(add, fc2, fc3)

			if err := input1.Error(); err != nil {
				t.Fatal(err)
			}
			if err := fc1.Error(); err != nil {
				t.Fatal(err)
			}
			if err := tanh.Error(); err != nil {
				t.Fatal(err)
			}
			if err := fc2.Error(); err != nil {
				t.Fatal(err)
			}
			if err := input2.Error(); err != nil {
				t.Fatal(err)
			}
			if err := fc3.Error(); err != nil {
				t.Fatal(err)
			}
			if err := add.Error(); err != nil {
				t.Fatal(err)
			}
			if err := concat.Error(); err != nil {
				t.Fatal(err)
			}
		})

		t.Run("two-branch Input→FC→Tanh→FC and Input→FC merged by Add, then Concat of Add and both branches stream | Cursor() on every node | returns node with the correct layer type", func(t *testing.T) {
			input1 := stream.Input()
			fc1 := stream.FC(&layers.FCConfig{Outputs: 4})(input1)
			tanh := stream.Tanh()(fc1)
			fc2 := stream.FC(&layers.FCConfig{Outputs: 2})(tanh)
			input2 := stream.Input()
			fc3 := stream.FC(&layers.FCConfig{Outputs: 2})(input2)
			add := stream.Add()(fc2, fc3)
			concat := stream.Concat(&layers.ConcatConfig{Dim: 1})(add, fc2, fc3)

			ninput1 := input1.Cursor().(*node.Node)
			nfc1 := fc1.Cursor().(*node.Node)
			ntanh := tanh.Cursor().(*node.Node)
			nfc2 := fc2.Cursor().(*node.Node)
			ninput2 := input2.Cursor().(*node.Node)
			nfc3 := fc3.Cursor().(*node.Node)
			nadd := add.Cursor().(*node.Node)
			nconcat := concat.Cursor().(*node.Node)

			if _, ok := ninput1.Layer().(*layers.Input); !ok {
				t.Fatal("expected stream's cursor to have 'Input' layer")
			}
			if _, ok := nfc1.Layer().(*layers.FC); !ok {
				t.Fatal("expected stream's cursor to have 'FC' layer")
			}
			if _, ok := ntanh.Layer().(*activations.Tanh); !ok {
				t.Fatal("expected stream's cursor to have 'Tanh' layer")
			}
			if _, ok := nfc2.Layer().(*layers.FC); !ok {
				t.Fatal("expected stream's cursor to have 'FC' layer")
			}
			if _, ok := ninput2.Layer().(*layers.Input); !ok {
				t.Fatal("expected stream's cursor to have 'Input' layer")
			}
			if _, ok := nfc3.Layer().(*layers.FC); !ok {
				t.Fatal("expected stream's cursor to have 'FC' layer")
			}
			if _, ok := nadd.Layer().(*layers.Add); !ok {
				t.Fatal("expected stream's cursor to have 'Add' layer")
			}
			if _, ok := nconcat.Layer().(*layers.Concat); !ok {
				t.Fatal("expected stream's cursor to have 'Concat' layer")
			}
		})

		t.Run("two-branch Input→FC→Tanh→FC and Input→FC merged by Add, then Concat of Add and both branches stream | Parents() and Children() on every node | returns links of a correct two-branch graph", func(t *testing.T) {
			input1 := stream.Input()
			fc1 := stream.FC(&layers.FCConfig{Outputs: 4})(input1)
			tanh := stream.Tanh()(fc1)
			fc2 := stream.FC(&layers.FCConfig{Outputs: 2})(tanh)
			input2 := stream.Input()
			fc3 := stream.FC(&layers.FCConfig{Outputs: 2})(input2)
			add := stream.Add()(fc2, fc3)
			concat := stream.Concat(&layers.ConcatConfig{Dim: 1})(add, fc2, fc3)

			ninput1 := input1.Cursor().(*node.Node)
			nfc1 := fc1.Cursor().(*node.Node)
			ntanh := tanh.Cursor().(*node.Node)
			nfc2 := fc2.Cursor().(*node.Node)
			ninput2 := input2.Cursor().(*node.Node)
			nfc3 := fc3.Cursor().(*node.Node)
			nadd := add.Cursor().(*node.Node)
			nconcat := concat.Cursor().(*node.Node)

			if !slices.Equal(ninput1.Parents(), nil) {
				t.Fatal("unexpected node Parents")
			}
			if !slices.Equal(nfc1.Parents(), []*node.Node{ninput1}) {
				t.Fatal("unexpected node Parents")
			}
			if !slices.Equal(ntanh.Parents(), []*node.Node{nfc1}) {
				t.Fatal("unexpected node Parents")
			}
			if !slices.Equal(nfc2.Parents(), []*node.Node{ntanh}) {
				t.Fatal("unexpected node Parents")
			}
			if !slices.Equal(ninput2.Parents(), nil) {
				t.Fatal("unexpected node Parents")
			}
			if !slices.Equal(nfc3.Parents(), []*node.Node{ninput2}) {
				t.Fatal("unexpected node Parents")
			}
			if !slices.Equal(nadd.Parents(), []*node.Node{nfc2, nfc3}) {
				t.Fatal("unexpected node Parents")
			}
			if !slices.Equal(nconcat.Parents(), []*node.Node{nadd, nfc2, nfc3}) {
				t.Fatal("unexpected node Parents")
			}
			if !slices.Equal(ninput1.Children(), []*node.Node{nfc1}) {
				t.Fatal("unexpected node Children")
			}
			if !slices.Equal(nfc1.Children(), []*node.Node{ntanh}) {
				t.Fatal("unexpected node Children")
			}
			if !slices.Equal(ntanh.Children(), []*node.Node{nfc2}) {
				t.Fatal("unexpected node Children")
			}
			if !slices.Equal(nfc2.Children(), []*node.Node{nadd, nconcat}) {
				t.Fatal("unexpected node Children")
			}
			if !slices.Equal(ninput2.Children(), []*node.Node{nfc3}) {
				t.Fatal("unexpected node Children")
			}
			if !slices.Equal(nfc3.Children(), []*node.Node{nadd, nconcat}) {
				t.Fatal("unexpected node Children")
			}
			if !slices.Equal(nadd.Children(), []*node.Node{nconcat}) {
				t.Fatal("unexpected node Children")
			}
			if !slices.Equal(nconcat.Children(), nil) {
				t.Fatal("unexpected node Children")
			}
		})

		t.Run("two-branch Input→FC→Tanh→FC and Input→FC merged by Add, then Concat of Add and both branches stream | NLayer() on every node | returns correct depth in graph", func(t *testing.T) {
			input1 := stream.Input()
			fc1 := stream.FC(&layers.FCConfig{Outputs: 4})(input1)
			tanh := stream.Tanh()(fc1)
			fc2 := stream.FC(&layers.FCConfig{Outputs: 2})(tanh)
			input2 := stream.Input()
			fc3 := stream.FC(&layers.FCConfig{Outputs: 2})(input2)
			add := stream.Add()(fc2, fc3)
			concat := stream.Concat(&layers.ConcatConfig{Dim: 1})(add, fc2, fc3)

			ninput1 := input1.Cursor().(*node.Node)
			nfc1 := fc1.Cursor().(*node.Node)
			ntanh := tanh.Cursor().(*node.Node)
			nfc2 := fc2.Cursor().(*node.Node)
			ninput2 := input2.Cursor().(*node.Node)
			nfc3 := fc3.Cursor().(*node.Node)
			nadd := add.Cursor().(*node.Node)
			nconcat := concat.Cursor().(*node.Node)

			if ninput1.NLayer() != 0 {
				t.Fatal("unexpected node NLayer")
			}
			if nfc1.NLayer() != 1 {
				t.Fatal("unexpected node NLayer")
			}
			if ntanh.NLayer() != 2 {
				t.Fatal("unexpected node NLayer")
			}
			if nfc2.NLayer() != 3 {
				t.Fatal("unexpected node NLayer")
			}
			if ninput2.NLayer() != 0 {
				t.Fatal("unexpected node NLayer")
			}
			if nfc3.NLayer() != 1 {
				t.Fatal("unexpected node NLayer")
			}
			if nadd.NLayer() != 4 {
				t.Fatal("unexpected node NLayer")
			}
			if nconcat.NLayer() != 5 {
				t.Fatal("unexpected node NLayer")
			}
		})

		// ============================== validations ==============================

		t.Run("FC(nil) in stream | Error() on FC node | returns nil config error", func(t *testing.T) {
			input := stream.Input()
			tanh := stream.Tanh()(input)
			fc := stream.FC(nil)(tanh)

			if err := fc.Error(); err == nil {
				t.Fatal("expected error in the stream")
			} else {
				h := `
(Layer 2): FC config data validation failed: expected config not to be nil`
				if msg := err.Error(); msg != h {
					t.Fatal("unexpected error message returned")
				}
			}
		})

		t.Run("FC(nil) in stream | Error() on downstream Sigmoid node | returns propagated nil config error", func(t *testing.T) {
			input := stream.Input()
			tanh := stream.Tanh()(input)
			fc := stream.FC(nil)(tanh)
			sigmoid := stream.Sigmoid()(fc)

			if err := sigmoid.Error(); err == nil {
				t.Fatal("expected error in the stream")
			} else {
				h := `
(Layer 2): FC config data validation failed: expected config not to be nil`
				if msg := err.Error(); msg != h {
					t.Fatal("unexpected error message returned")
				}
			}
		})

		t.Run("FC(nil) followed by FC(Outputs:-1) in stream | Error() on second FC node | returns both accumulated errors", func(t *testing.T) {
			input := stream.Input()
			tanh := stream.Tanh()(input)
			fc1 := stream.FC(nil)(tanh)
			sigmoid := stream.Sigmoid()(fc1)
			fc2 := stream.FC(&layers.FCConfig{Outputs: -1})(sigmoid)

			if err := fc2.Error(); err == nil {
				t.Fatal("expected error in the stream")
			} else {
				h := `
(Layer 2): FC config data validation failed: expected config not to be nil
(Layer 4): FC config data validation failed: expected 'Outputs' to be positive: got (-1)`
				if msg := err.Error(); msg != h {
					t.Fatal("unexpected error message returned")
				}
			}
		})

		t.Run("two-branch stream with FC(nil), FC(Outputs:-1), and Softmax(Dim:-2) | Error() on output node | returns aggregated errors from both branches", func(t *testing.T) {
			input1 := stream.Input()
			input2 := stream.Input()
			tanh1 := stream.Tanh()(input1)
			tanh2 := stream.Tanh()(input2)
			fc11 := stream.FC(nil)(tanh1)
			fc12 := stream.FC(nil)(tanh2)
			sigmoid1 := stream.Sigmoid()(fc11)
			sigmoid2 := stream.Sigmoid()(fc12)
			fc21 := stream.FC(&layers.FCConfig{Outputs: -1})(sigmoid1)
			fc22 := stream.FC(&layers.FCConfig{Outputs: -1})(sigmoid2)
			output := stream.Softmax(&activations.SoftmaxConfig{Dim: -2})(fc21, fc22)

			if err := output.Error(); err == nil {
				t.Fatal("expected error in the stream")
			} else {
				h := `
(Layer 2): FC config data validation failed: expected config not to be nil
(Layer 2): FC config data validation failed: expected config not to be nil
(Layer 4): FC config data validation failed: expected 'Outputs' to be positive: got (-1)
(Layer 4): FC config data validation failed: expected 'Outputs' to be positive: got (-1)
(Layer 5): Softmax config data validation failed: expected 'Dim' not to be negative: got (-2)`
				if msg := err.Error(); msg != h {
					t.Fatal("unexpected error message returned")
				}
			}
		})
	})
}
