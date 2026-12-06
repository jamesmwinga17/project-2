CXX = g++
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra -pedantic

HEADERS = Tensor.h Layer.h MLP.h Inference.h

.PHONY: all test run clean

all: main tests

main: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) main.cpp -o main

tests: test.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) test.cpp -o tests

test: tests
	./tests

run: main
	./main

clean:
	rm -f main tests model.txt test_model.txt