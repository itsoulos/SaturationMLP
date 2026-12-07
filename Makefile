CXX ?= g++
CXXFLAGS ?= -O3 -std=gnu++17
saturation: main.cpp MLMODELS/tolmin.cc MLMODELS/problem.cc
	$(CXX) $(CXXFLAGS) -I. $^ -o $@
clean:
	rm -f saturation
