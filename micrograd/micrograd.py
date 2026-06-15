import marimo

__generated_with = "0.23.8"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    # MICRO-GRAD Luminary

    > Understanding `Neural Nets and Machine Learning Basics` with math expressions, derivatives, back propagation, gradient descent and to codify it.

    Reference: Andrew Karpathy's micrograd.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Concepts

    Let us refresh few terminologies that would be useful, before we tread along.
    """)
    return


@app.cell
def _():
    # Import few python libs to codify the conceptual understanding.

    import math
    import numpy as np

    import polars as pl
    import marimo as mo
    import matplotlib.pyplot as plt


    return math, mo, np, pl, plt


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### **Derivative / Slope / Gradient** :

    A Measure which determines the how the output changes with respect to its input with a small nudge.
    $$
        \frac{f(x + h) - f(x)}{h}
    $$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Consider the expression: $L = d * f$

    $$
    \begin{aligned}
    & \frac{dL}{df} = ? \\
    & \lim_{h \to 0} \frac{f(x + h) - f(x)}{h} \\
    & \frac{d(f + h) - (d \cdot f)}{h} \\
    & \frac{df + dh - df}{h} \\
    & \frac{dh}{h} = d
    \end{aligned}
    $$
    """)
    return


@app.cell
def _():
    def calc_slope():
        def f(x):
            return 3 * x**2 - 5 * x + 2

    # Let us provide a small nudge `h` to the input `x`, which results in positive increment. If the nudge increased the output by a small value, the gradient is +ve, otherwise -ve at that point. 

        h = .0000001
        x = 3.0
        print(f" Nudge to Output : {f(x)} ->  {f(x + h)}")

        slope = ( f(x + h) - f(x) ) / h 
        slope
        print(f" Slope/Gradient: {slope}")

    calc_slope()


    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    It is obtained by a process called differentiation. Recollecting it, from our high school math.

    Example:

    $$
    f(x): y = 3x^2  - 5x + 2
    $$

    $$
    f^1(x): y^1 : \frac{dy}{dx} = 6x - 5
    $$

    Let us visualize it, with a plot and change values with a point slider to see how the gradients change at different points.
    """)
    return


@app.cell
def _(mo, np, plt):
    def plot_derivative(n):
        def f(x):
            return 3 * x**2 - 5 * x + 2

        # def grad(x):
        #     return 6 * x - 5

        def grad(x):
            h = 0.0000001
            return (f(x + h) - f(x)) / h 

        # Calculate the tangent line equation: y - f(n) = f'(n) * (x - n)
        # y = f'(n) * (x - n) + f(n)
        def tangent_line(x):
            return grad(n) * (x - n) + f(n)

        x_vals = np.linspace(n - 2, n + 2, 100)

        plt.figure(figsize=(10, 6))
        plt.plot(x_vals, f(x_vals), label=r'$f(x) = 3x^2 - 5x + 2$', color='blue')
        plt.plot(x_vals, tangent_line(x_vals), label=f"Tangent at x={n:.2f}: y={grad(n):.2f}x + {f(n) - grad(n)*n:.2f}", color='red', linestyle='--')

        plt.scatter([n], [f(n)], color='blue', zorder=5, label=f'f({n:.2f})={f(n):.2f} grad={grad(n):.2f}')

        plt.title(f'Function and Tangent Line at x={n:.2f}')
        plt.xlabel('x')
        plt.ylabel('y')
        plt.axhline(0, color='black', linewidth=0.5)
        plt.axvline(0, color='black', linewidth=0.5)
        plt.legend()
        plt.grid(True, alpha=0.3)
        return plt.gca()

    n_slider = mo.ui.slider(start=-5, stop=5, step=0.1, value=0, label="Point n")
    n_slider
    return n_slider, plot_derivative


@app.cell
def _(n_slider, plot_derivative):
    plot_derivative(n_slider.value)
    return


@app.cell
def _():
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Mathematical Expression

    Let us construct a mathematical expression and visualize it as a graph of formation or arrival at the value. Before that let's build up a bunch of useful utility code to store data and gradients of an expression for every invariant and visualize it.
    """)
    return


@app.cell
def _(math):
    # Supporting code for viz
    from graphviz import Digraph

    def trace(root):
        # Builds a set of all nodes and edges in a graph.
        nodes, edges = set(), set()

        def build(v):
            if v not in nodes:
                nodes.add(v)
                for child in v._prev:
                    edges.add((child, v))
                    build(child)

        build(root)

        return nodes, edges


    def draw_dot(root):
        dot = Digraph(format='svg', graph_attr={'rankdir': 'LR'}) # left to right

        nodes, edges = trace(root)
        for n in nodes:
            uid = str(id(n))

            # for any value in the graph, create a rectangular record node for it.
            dot.node(name = uid, label = "{ %s |  data %.4f | grad %.4f }" % (n.label, n.data, n.grad), shape='record')

            if n._op:
                # if this value is a result of some op, create an op node for it.
                dot.node(name = uid + n._op, label = n._op)
                # and connect this node to it
                dot.edge(uid + n._op, uid)

        for n1, n2 in edges:
            # connect n1 to the op node of n2
            dot.edge(str(id(n1)), str(id(n2)) + n2._op)

        return dot


    # Value Object to encapsulate scalar value and its gradient
    class Value:
        def __init__(self, data, _children = (), _op = '', label=''):
            self.data = data
            self.grad = 0.0  # gradient or slope of the func w.r.t to this value

            self._backward = lambda: None  # function

            self._prev = _children 
            self._op = _op
            self.label = label

        def __repr__(self):
            return f"({self.label}| {self.data})" 

        def __add__(self, other):
            other = other if isinstance(other, Value) else Value(other) 
            out = Value(self.data + other.data, (self, other), _op = '+')

            def _backward():
                self.grad += 1.0 * out.grad
                other.grad += 1.0 * out.grad
            out._backward = _backward

            return out

        def __radd__(self, other): # other + self
            return self + other

        def __rsub__(self, other): # other - self
            return Value(other) - self

        def __neg__(self):
            return self * -1

        def __sub__(self, other):
            return self + (-other)

        def __mul__(self, other):
            other = other if isinstance(other, Value) else Value(other) 
            out = Value(self.data * other.data, (self, other), _op = '*')

            def _backward():
                self.grad += other.data * out.grad
                other.grad += self.data * out.grad
            out._backward = _backward

            return out

        def __rmul__(self, other):
            return self * other

        def __truediv__(self, other):
            return self * other**-1

        def __pow__(self, other):
            assert isinstance(other, (int, float)), "only supporting int/float powers"
            out = Value(self.data ** other, (self, ), f'**{other}')

            def _backward():
                self.grad += other * (self.data ** (other - 1)) * out.grad
            out._backward = _backward 

            return out

        def tanh(self):
            x = self.data
            t = (math.exp(2*x) -1)/(math.exp(2*x) + 1)
            out = Value(t, (self, ), 'tanh')

            def _backward():
                self.grad += (1 - t**2) * out.grad
            out._backward = _backward

            return out

        def exp(self):
            x = self.data
            out = Value(math.exp(x), (self, ), 'exp')

            def _backward():
                self.grad += out.data * out.grad
            out._backward = _backward

            return out

        def backward(self):

            topo = [] 
            visited = set()

            def build_topo(v):
                if v not in visited:
                    visited.add(v)
                    for child in v._prev:
                        build_topo(child)
                    topo.append(v)

            build_topo(self)

            self.grad = 1.0
            for node in reversed(topo):
                node._backward()

    return Value, draw_dot, trace


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Calculating gradients and backpropagating:

    Consider the mathematical expression:
    $$ L = (a * b) + c * f $$
    where,
        ```
        a = 2
        b = -3
        c = 10
        f = -2

        ```

    Now, if he had to determine how L (the output) changes with respect a (one of the inputs). Then we can determine it by its gradient or slope `dL/da` .

    Similarly, all the gradients and slopes of the invariants in the expression can be computed that signify the weights of model which are derived by backpropagating.
    """)
    return


@app.cell
def _(Value):
    def cal_grad():
        h = 0.0001

        a = Value(2, label='a')
        b = Value(-3, label='b')
        c = Value(10, label='c')
        e = a*b; e.label = 'e'
        d = e + c; d.label = 'd'
        f = Value(-2.0, label='f')
        L = d * f; L.label = 'L'
        L1 = L.data

        a = Value(2 + h, label='a')  # Bump a
        b = Value(-3, label='b')
        c = Value(10, label='c')
        e = a*b; e.label = 'e'
        d = e + c; d.label = 'd'
        f = Value(-2.0, label='f')
        L = d * f; L.label = 'L'
        L2 = L.data

        slope = (L2 - L1)/h
        return slope

    cal_grad()
    return


@app.cell
def _(Value):
    def forward_pass():
        a = Value(2, label='a')
        b = Value(-3, label='b')
        c = Value(10, label='c')
        e = a*b; e.label = 'e'
        d = e + c; d.label = 'd'
        f = Value(-2.0, label='f')
        L = d * f; L.label = 'L'
        print(L)

        return L


    return (forward_pass,)


@app.cell
def _(draw_dot, forward_pass):
    L = forward_pass()
    draw_dot(L)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    The above graph plot represents the forward pass of the math expression, which computes the final data value `L = -8.0`.

    Now, if with the known values of inputs (a, b, c & f) we obtain L. And we want to know how the change occurs at different stages in the graph, we need the Chain Rule of Differentiation to be applied to determine the gradients at every stage.

    ## Backpropagation

    Let us start with `L`.
    Changing L by a small nudge changes L by the same amount.
    > `L.grad = 1.0`

    Now, if we slightly nudge d in the expression: `L = d * f` , what is the change in L w.r.t d.

    dL/dd = ?

    **Proof**:
    ```
    [f(x + h) - f(x)] / h
    [(d + h) * f - (d * f)] / h
    [df + fh - df] / h
    fh /h
    f
    ```

    So
    > `d.grad = -2 # value of f`

    Similarly, `dL/df = d`, so

    > `f.grad = 4 # value of d`
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Chain Rule

    Now that we have calculated prev derivatives, lets go one step backwards.

    WANT: `dL/dc`

    KNOW: `dL/dd`
    CALCULATE: `dd/dc` & `dd/de`

    From chain rule:
    $$ \frac{dL}{dc} = \frac{dL}{dd} * \frac{dd}{dc} $$

    With respect to addition
    ```
    # Derivative of d w.r.t c:
    dd/dc = [(c + h) + e] - (c + e)] / h
    = h / h
    = 1

    # Derivative of d w.r.t e:
    dd/de = [c + (e + h)] - (c + e)] / h
    = h / h
    = 1
    ```
    So, by chain rule:

    `dL/dc = -2 * 1`
    > c.grad = -2

    and similarly

    `dL/de = -2 * 1`
    > e.grad = -2


    * Whenever, there's an addition the gradient flows backwards to each of the additives.
    * During a multiplication, its the gradient of the other expression multiplied by the forward gradient (by chain rule)

    > So, we can keep deriving the gradients in a backward pass and arrive at our inputs. Or we can codify it in our backward logic and use it. We can see this application in our upcoming Neural Nets expression.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ###  Understanding Neural Nets

    Let us consider a simple neural network expression with a two dimensional network and work it out for comprehension.

    $$ o = w1*x1 + w2*x2 + b $$
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Let us build the math expression
    $$ o=w1∗x1+w2∗x2+b $$
    """)
    return


@app.cell
def _(Value):
    def build_neural_net():
        # inputs x1, x2
        x1 = Value(2.0, label='x1')
        x2 = Value(0.0, label='x2')
    
        # Weights w1, w2
        w1 = Value(-3.0, label='w1')
        w2 = Value(1.0, label='w2')
    
        # Bias of the neuron
        b = Value(6.881373587, label='b')
    
        # x1w1 + x2w2 + b
        x1w1 = x1 * w1; x1w1.label = 'x1w1'
        x2w2 = x2 * w2; x2w2.label = 'x2w2'
    
        x1w1x2w2 = x1w1 + x2w2; x1w1x2w2.label = 'x1w1 + x2w2'
        n = x1w1x2w2 + b; n.label = 'n'
    
        e = (2 * n).exp()
        o = (e - 1) / (e +1)
        o.label = 'o'
    
        o.backward()
        return o


    return (build_neural_net,)


@app.cell
def _(build_neural_net, draw_dot):
    # Visualize 
    draw_dot(build_neural_net())
    return


@app.cell
def _(mo, o, pl, trace):
    # Alternate representation

    def get_graph_data(root):
        nodes, _ = trace(root)
        return pl.DataFrame({
            "label": [n.label for n in nodes],
            "data": [n.data for n in nodes],
            "grad": [n.grad for n in nodes],
            "op": [n._op if n._op else None for n in nodes]
        }, strict=False)

    # This creates an interactive, sortable table in your notebook
    df_graph = get_graph_data(o)
    mo.ui.dataframe(df_graph)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ### Torch

    Torch is like micro-grad, but just specialized and more effecient, with lots of operation in parallel.
    """)
    return


@app.cell
def _():
    import torch
    import random

    torch.Tensor([[1,2,3], [4,5,6]])
    return random, torch


@app.cell
def _(torch):
    x1 = torch.Tensor([2.0]).double() ; x1.requires_grad = True
    x2 = torch.Tensor([0.0]).double() ; x2.requires_grad = True
    w1 = torch.Tensor([-3.0]).double() ; w1.requires_grad = True
    w2 = torch.Tensor([1.0]).double() ; w2.requires_grad = True
    b = torch.Tensor([6.881373587]).double()  ; b.requires_grad = True

    n = x1*w1 + x2*w2 + b 
    o = torch.tanh(n)

    print(o.data.item())
    o.backward()

    print('----') 
    print('x2', x2.grad.item())
    print('w2', w2.grad.item())
    print('x1', x1.grad.item())
    print('w1', w1.grad.item())
    return (o,)


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    ## Multi Layer Perceptron (MLP) :

    Let us build a MLP with:
    - input layers: 3
    - intermediate layer: [4 , 4]
    - output layer: 1
    """)
    return


@app.cell
def _(Value, random):
    class Neuron:

        def __init__(self, nin):
            self.w = [Value(random.uniform(-1, 1)) for _ in range(nin)]
            self.b = Value(random.uniform(-1, 1))

        def __call__(self, x):
            # w*x + b
            act = sum((wi * xi for wi, xi in zip(self.w, x)), self.b)
            out = act.tanh()
            return out

        def parameters(self):
            return self.w + [self.b] 

    class Layer:

        def __init__(self, nin, nout):
            self.neurons = [Neuron(nin) for _ in range(nout)]

        def __call__(self, x):
            outs = [n(x) for n in self.neurons]
            return outs[0] if len(outs) == 1 else outs

        def parameters(self):
            return [p for neuron in self.neurons for p in neuron.parameters()] 


    class MLP:
        def __init__(self, nin, nouts):
            sz = [nin] + nouts 
            self.layers = [Layer(sz[i], sz[i+1]) for i in range(len(nouts))] 

        def __call__(self, x):
            for layer in self.layers:
                x = layer(x)
            return x 

        def parameters(self):
            return [p for layer in self.layers for p in layer.parameters()] 

    return (MLP,)


@app.cell
def _(MLP):
    # Initialize Network with the network assumed earlier.

    x = [2.0, 3.0, -1.0]
    mlp = MLP(3, [4, 4, 1])
    mlp(x)
    return (mlp,)


@app.cell
def _(mlp):
    # Weights and biases in the neural net
    mlp.parameters()  
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
    Now consider the following input data and the desired targets to train with an MLP. The idea is to compute the loss in the forward pass and backpropagate to find the respective gradients and minimize the loss through gradient descent.
    """)
    return


@app.cell
def _(mlp):
    xs = [
        [2.0, 3.0, -1.0],
        [3.0, -1.0, 0.5],
        [0.5, 1.0, 1.0],
        [1.0, 1.0, -1.0],
    ]

    ys = [1.0, -1.0, -1.0, 1.0] # desired targets

    # Do it iteratively : Forward pass, Backward pass, Update Weights . 


    def train_it(k):
        # Forward Pass
        ypred = [mlp(x) for x in xs]
        loss = sum((yout - ygt) ** 2 for ygt, yout in zip(ys, ypred))
    
        # Backward Pass
        for p in mlp.parameters():  # set to zero-grad before backpropagating.
            p.grad = 0.0
        loss.backward()
    
        # Update Weights
        for p in mlp.parameters():
            p.data += -0.01 * p.grad # Gradient Descent: -ve because we want to minimize the loss. 
    
        print ( "Y Pred:", [f"{y.data:.5f}" for y in ypred])
        print (f"Current Step: {k} , Loss: {loss}\n")

    return (train_it,)


@app.cell
def _(train_it):
    for i in range(1, 20):
        train_it(i)
    return


@app.cell
def _():


    return


@app.cell
def _():
    return


@app.cell
def _():
    return


if __name__ == "__main__":
    app.run()
