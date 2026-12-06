# Project 2: Building an MLP Using Tensors

## Project Overview

This project extends the Tensor class developed
in Project 1 to implement a Multi-Layer Perceptron
for simulated RGB image classification.

The program classifies randomly generated
32 x 32 RGB images into five classes.

## Project Type

Individual project.

## Network Architecture

Input: 3072 features
Hidden layer: 128 neurons
Activation: ReLU
Output layer: 5 classes

## Files

Tensor.h - Tensor operations
Layer.h - Neural network layers
MLP.h - Network and model file I/O
Inference.h - Batch inference and accuracy
main.cpp - Main demonstration
test.cpp - Automated tests
Makefile - Compilation instructions

## Compilation

make

## Running Tests

make test

## Running the Program

make run

## Cleaning Generated Files

make clean

## Expected Results

All 46 automated tests should pass.

The program generates 103 simulated images
and processes them in batches of 16.

Classification accuracy is expected to be
approximately 20 percent because the model
is not trained and labels are random.

The program saves model parameters to model.txt
and reloads them into an identical architecture
to verify consistent predictions.