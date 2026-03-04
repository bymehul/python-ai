CXX ?= g++
AR ?= ar
CXXFLAGS ?= -O3 -march=native -std=c++20 -fopenmp -Wall -Wextra -Wpedantic -DNDEBUG
CPPFLAGS ?= -Iinclude

OBJDIR := build/obj
BINDIR := .
LIB := libvtcore.a

LIB_SRCS := src/vtcore/vtcore.cpp
LIB_OBJS := $(OBJDIR)/vtcore.o

APP_TRAIN := $(BINDIR)/vt_train
APP_ASK := $(BINDIR)/vt_ask

.PHONY: all clean

all: $(LIB) $(APP_TRAIN) $(APP_ASK)

$(OBJDIR):
	mkdir -p $(OBJDIR)

$(OBJDIR)/vtcore.o: src/vtcore/vtcore.cpp include/vtcore/vtcore.hpp | $(OBJDIR)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(LIB): $(LIB_OBJS)
	$(AR) rcs $@ $^

$(APP_TRAIN): apps/train_main.cpp $(LIB) include/vtcore/vtcore.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -L. -lvtcore -o $@

$(APP_ASK): apps/ask_main.cpp $(LIB) include/vtcore/vtcore.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< -L. -lvtcore -o $@

clean:
	rm -rf $(OBJDIR) $(LIB) $(APP_TRAIN) $(APP_ASK)

