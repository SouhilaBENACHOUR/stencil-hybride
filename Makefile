CC      = gcc
MPICC   = mpicc
# -ffast-math enables flush-to-zero (avoids slow denormal floats)
CFLAGS += -Wall -g -O3 -ffast-math
LDLIBS += -lm -lrt

all: stencil stencil_mpi

stencil: stencil.c
	$(CC) $(CFLAGS) $< $(LDLIBS) -o $@

stencil_mpi: stencil_mpi.c
	$(MPICC) $(CFLAGS) $< $(LDLIBS) -o $@

clean:
	-rm -f stencil stencil_mpi

mrproper: clean
	-rm -f *~

archive: stencil.c Makefile
	( cd .. ; tar czf stencil.tar.gz stencil/ )
