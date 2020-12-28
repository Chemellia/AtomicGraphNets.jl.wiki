This page introduces the bare minimum graph theory concepts to understand the math behind graph convolution. It is NOT intended as an exhaustive resource, but rather as a practical jumpstart.

## What is a graph?
A graph is an object described by a set of nodes **nodes** and a set of **edges** that connect them:

<img src="https://github.com/aced-differentiate/AtomicGraphNets.jl/blob/master/img/graph.png" width="400">

This is a useful data structure for all kinds of things, such as [bridges in German cities](https://en.wikipedia.org/wiki/Seven_Bridges_of_K%C3%B6nigsberg), [social networks](https://en.wikipedia.org/wiki/Social_network_analysis#:~:text=Social%20network%20analysis%20(SNA)%20is,or%20interactions)%20that%20connect%20them.), and many other applications. In this package, we're interested in using graphs to represent structures made of atoms such as crystals and molecules. Think of those ball-and-stick models from high school chemistry class.

So how do we represent graphs in a computer so that we can do things like machine learning on them? We turn them into matrices! Read on, dear friend...

## Adjacency matrix

First, we assign numbers to each node, like so...

<img src="https://github.com/aced-differentiate/AtomicGraphNets.jl/blob/master/img/graph_numbers.png" width="400">

The first type of matrix (and, I would argue, the core one, as it has all the information used to build the other ones we will discuss) is the **adjacency matrix**. It is a square matrix with a size equal to the number of nodes. The entry at _(i,j)_ is 1 if node _i_ is connected to node _j_, and zero otherwise:

<img src="https://github.com/aced-differentiate/AtomicGraphNets.jl/blob/master/img/Amatrix.png" width="300">

Note that a node can also be connected to itself (a **self-loop**):

<img src="https://github.com/aced-differentiate/AtomicGraphNets.jl/blob/master/img/graph_selfloop.png" width="400">
<img src="https://github.com/aced-differentiate/AtomicGraphNets.jl/blob/master/img/A_selfloop.png" width="300">

A few potential complications to this idea...

### Weighted graphs
If, rather than only 1's or 0's, we allow a continuum of values in the adjacency matrix, this is known as a **weighted graph**. AtomGraph objects as defined in ChemistryFeaturization.jl ARE weighted graphs, and the weights are scaled (without loss of generality) such that the largest weight is equal to 1. For more on how weights are calculated, see [the ChemistryFeaturization.jl documentation](https://github.com/aced-differentiate/ChemistryFeaturization.jl/wiki/Building-Atomic-Graphs).

### Directed graphs
As introduced above, the adjacency matrix is symmetric (entry _(i,j)_ is equal to entry _(j,i)_). While this IS always the case in the atomic graphs we work with, it need not be. A graph with a nonsymmetric adjacency matrix is known as a **directed graph**.

## Degree matrix
The **degree matrix** of a graph is a diagonal matrix that describes how many edge terminations are at each node. So for our self-looped graph above, the degree matrix is:

<img src="https://github.com/aced-differentiate/AtomicGraphNets.jl/blob/master/img/Dmatrix.png" width="300">

## Graph Laplacian
Okay, now we have all the pieces we need to understand the centerpiece of graph convolution, the **Laplacian matrix**.

## Remarks
* equivariance to node indexing
* when to have an edge?
* normalized laplacian