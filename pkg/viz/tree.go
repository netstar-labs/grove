package viz

import (
	"errors"
	"fmt"
	"html/template"
	"math"
	"strings"

	"github.com/netstar-labs/grove"
)

// TreeOptions shape a tree path.
type TreeOptions struct {
	// Names are the feature names by index; a missing one is drawn "f<index>".
	Names []string
	// X is the row, so each step can show the row's value against the
	// threshold. If nil the steps show the test and the way taken only.
	X []float64
	// Label names the row, for the chart's accessible name.
	Label string
}

type treeStep struct {
	node      grove.Node
	feature   string
	val       float64
	left      bool // the way the row went
	other     string
	otherSide string
}

// TreePath draws one row's route through one tree: a column of the nodes the
// row passed, each showing its test and which way the row went, with the branch
// it did not take beside it, summarised as a leaf or as a subtree's size and
// leaf range. The route ends at the leaf, which is what the tree adds to the
// row's raw score. Drawing the path alone keeps the chart the same size for a
// tree of any depth or width, and it is the part of a tree that decided this
// row. nodes and path are what Model.TreeNodes and Model.TreePath return.
//
// It refuses a path that is not a root-to-leaf walk of nodes, and nodes that
// loop or point outside themselves. It returns the chart (an SVG and a table of
// the steps) as markup for a Section.
func TreePath(nodes []grove.Node, path []int, o TreeOptions) (template.HTML, error) {
	if len(nodes) == 0 || len(path) == 0 {
		return "", errors.New("viz: no tree or no path to draw")
	}
	if path[0] != 0 {
		return "", fmt.Errorf("viz: path starts at node %d, not the root", path[0])
	}
	inRange := func(i int) bool { return i >= 0 && i < len(nodes) }
	name := func(f int) string {
		if f >= 0 && f < len(o.Names) && o.Names[f] != "" {
			return o.Names[f]
		}
		return fmt.Sprintf("f%d", f)
	}
	var steps []treeStep
	for s := 0; s+1 < len(path); s++ {
		if !inRange(path[s]) || !inRange(path[s+1]) {
			return "", fmt.Errorf("viz: path step %d leaves the tree's %d nodes", s, len(nodes))
		}
		n := nodes[path[s]]
		if n.Leaf {
			return "", fmt.Errorf("viz: path goes on past the leaf at node %d", path[s])
		}
		next := path[s+1]
		if next != n.Left && next != n.Right {
			return "", fmt.Errorf("viz: node %d is not a child of node %d", next, path[s])
		}
		goLeft := next == n.Left
		sib, side := n.Right, "right"
		if !goLeft {
			sib, side = n.Left, "left"
		}
		if !inRange(sib) {
			return "", fmt.Errorf("viz: node %d points at node %d, outside the tree", path[s], sib)
		}
		desc, err := describeBranch(nodes, sib)
		if err != nil {
			return "", err
		}
		val := math.NaN()
		if o.X != nil && n.Feature >= 0 && n.Feature < len(o.X) {
			val = o.X[n.Feature]
		}
		steps = append(steps, treeStep{node: n, feature: name(n.Feature), val: val, left: goLeft, other: desc, otherSide: side})
	}
	leaf := nodes[path[len(path)-1]]
	if !inRange(path[len(path)-1]) || !leaf.Leaf {
		return "", errors.New("viz: path does not end at a leaf")
	}
	if math.IsNaN(leaf.Value) || math.IsInf(leaf.Value, 0) {
		return "", errors.New("viz: the leaf's value is not finite")
	}

	const (
		W, pitch, boxH   = 760.0, 72.0, 46.0
		px0, pw, sx0, sw = 24.0, 372.0, 436.0, 300.0
	)
	H := 8 + pitch*float64(len(steps)+1)
	var b strings.Builder
	fmt.Fprintf(&b, `<figure><svg viewBox="0 0 %g %g" role="img" aria-label="%s">`, W, H,
		esc("The path of "+orRow(o.Label)+" through one tree, "+plural(len(steps), "test", "tests")+" to a leaf"))
	text := func(x, y float64, class, s string) {
		fmt.Fprintf(&b, `<text%s x="%s" y="%s">%s</text>`, classAttr(class), px(x), px(y), esc(s))
	}
	for i, s := range steps {
		y := 8 + pitch*float64(i)
		cy := y + boxH/2
		l1 := fmt.Sprintf("%s <= %s", s.feature, num(s.node.Threshold))
		var l2 string
		switch {
		case math.IsNaN(s.val) && o.X != nil:
			l2 = "row: missing, so " + side(s.left) + " (the learned default)"
		case math.IsNaN(s.val):
			l2 = "went " + side(s.left)
		case s.left:
			l2 = fmt.Sprintf("row: %s <= %s, so left", num(s.val), num(s.node.Threshold))
		default:
			l2 = fmt.Sprintf("row: %s > %s, so right", num(s.val), num(s.node.Threshold))
		}
		tip := fmt.Sprintf("%s; %s; gain %s, cover %s", l1, l2, num(s.node.Gain), num(s.node.Cover))
		fmt.Fprintf(&b, `<g><title>%s</title><rect class="node path" x="%g" y="%s" width="%g" height="%g" rx="6"/>`, esc(tip), px0, px(y), pw, boxH)
		text(px0+12, cy-5, "", trunc(l1, 50))
		text(px0+12, cy+13, "t2", trunc(l2, 56))
		b.WriteString(`</g>`)
		// The branch not taken.
		fmt.Fprintf(&b, `<line class="conn" x1="%g" x2="%g" y1="%s" y2="%s"/>`, px0+pw, sx0, px(cy), px(cy))
		fmt.Fprintf(&b, `<g><title>%s</title><rect class="node off" x="%g" y="%s" width="%g" height="%g" rx="6"/>`,
			esc("not taken, the "+s.otherSide+" branch: "+s.other), sx0, px(y), sw, boxH)
		text(sx0+12, cy-5, "t2", "not taken: the "+s.otherSide+" branch")
		text(sx0+12, cy+13, "t2", trunc(s.other, 44))
		b.WriteString(`</g>`)
		// The way down.
		fmt.Fprintf(&b, `<line class="here" x1="%g" x2="%g" y1="%s" y2="%s"/>`, px0+pw/2, px0+pw/2, px(y+boxH), px(y+pitch))
	}
	y := 8 + pitch*float64(len(steps))
	cy := y + boxH/2
	cls := "pos"
	if leaf.Value < 0 {
		cls = "neg"
	}
	fmt.Fprintf(&b, `<g><title>%s</title><rect class="node path" x="%g" y="%s" width="%g" height="%g" rx="6"/>`,
		esc("leaf: adds "+signedPlus(leaf.Value)+" to the score"), px0, px(y), pw, boxH)
	fmt.Fprintf(&b, `<rect class="bar %s" x="%g" y="%s" width="6" height="%g" rx="3" data-leaf="%s"/>`, cls, px0+8, px(y+8), boxH-16, esc(exact(leaf.Value)))
	text(px0+24, cy-5, "", "leaf "+signedPlus(leaf.Value))
	text(px0+24, cy+13, "t2", "this tree adds "+signedPlus(leaf.Value)+" to the row's score")
	b.WriteString(`</g></svg>`)

	b.WriteString(`<details><summary>Table view</summary><table><thead><tr><th>step</th><th>test</th><th class="n">row</th><th>went</th><th class="n">gain</th><th class="n">cover</th><th>branch not taken</th></tr></thead><tbody>`)
	for i, s := range steps {
		fmt.Fprintf(&b, `<tr><td>%d</td><td>%s</td><td class="n">%s</td><td>%s</td><td class="n">%s</td><td class="n">%s</td><td>%s: %s</td></tr>`,
			i+1, esc(s.feature+" <= "+num(s.node.Threshold)), esc(cellText(s.val)), side(s.left), esc(num(s.node.Gain)), esc(num(s.node.Cover)), s.otherSide, esc(s.other))
	}
	fmt.Fprintf(&b, `<tr class="here"><td>leaf</td><td></td><td></td><td></td><td></td><td></td><td>adds %s</td></tr>`, esc(signedPlus(leaf.Value)))
	b.WriteString(`</tbody></table></details></figure>`)
	return template.HTML(b.String()), nil
}

func side(left bool) string {
	if left {
		return "left"
	}
	return "right"
}

func classAttr(c string) string {
	if c == "" {
		return ""
	}
	return ` class="` + c + `"`
}

// describeBranch summarises the subtree at root: a leaf's value, or the subtree's
// size and the range of its leaves. It refuses a subtree that loops or points
// outside the tree.
func describeBranch(nodes []grove.Node, root int) (string, error) {
	seen := make([]bool, len(nodes))
	stack := []int{root}
	count, leaves := 0, 0
	lo, hi := math.Inf(1), math.Inf(-1)
	for len(stack) > 0 {
		i := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		if i < 0 || i >= len(nodes) {
			return "", fmt.Errorf("viz: a node points at node %d, outside the tree", i)
		}
		if seen[i] {
			return "", fmt.Errorf("viz: node %d is reached twice: the tree loops", i)
		}
		seen[i] = true
		count++
		n := nodes[i]
		if n.Leaf {
			leaves++
			lo, hi = math.Min(lo, n.Value), math.Max(hi, n.Value)
			continue
		}
		stack = append(stack, n.Left, n.Right)
	}
	if count == 1 {
		return "leaf " + signedPlus(nodes[root].Value), nil
	}
	return fmt.Sprintf("%s, leaves %s to %s", plural(count, "node", "nodes"), signedPlus(lo), signedPlus(hi)), nil
}
