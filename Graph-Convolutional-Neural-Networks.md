(this page is a work in progress, obviously)

# Basic Architecture
![](https://github.com/aced-differentiate/AtomicGraphNets.jl/blob/master/img/GCNN.png?raw=true)

This is the architecture of a typical graph convolutional neural network, or GCNN. There are three parts:
1) **Convolutional layers**: any user-defined number of these in succession
2) **Pooling layers**: Because input graphs may have differing numbers of nodes, but we want eventual output to be a standardized length, we need a pooling procedure to get the variable-length output of the convolutional layers to a standardized length. Typically this is via some kind of moving filter which could take (for example) the maxima or averages over each window.
3) **Dense layers**: Usually, the last few layers of the network are "standard" densely-connected layers.

AtomicGraphNets.jl provides a model-builder for this architecture called `Xie_model`, in homage to Tian Xie, the original developer of cgcnn.py. However, there are some differences between how our models and those ones work, particularly in the details of the convolutional operation...

# Comparison of cgcnn.py with AtomicGraphNets.jl