CC      = gcc
MPICC   = mpicc
# -ffast-math enables flush-to-zero (avoids slow denormal floats)
# keeps the order of float operations (bit-identical results)
CFLAGS += -Wall -g -O3 -ffast-math
LDLIBS += -lm -lrt

all: stencil stencil_mpi stencil_mpi_overlap stencil_mpi_iallreduce

stencil: stencil.c
	$(CC) $(CFLAGS) $< $(LDLIBS) -o $@

stencil_mpi: stencil_mpi.c
	$(MPICC) $(CFLAGS) $< $(LDLIBS) -o $@

stencil_mpi_overlap: stencil_mpi_overlap.c
	$(MPICC) $(CFLAGS) $< $(LDLIBS) -o $@

clean:
	-rm -f stencil stencil_mpi stencil_mpi_overlap stencil_mpi_iallreduce

mrproper: clean
	-rm -f *~

archive: stencil.c Makefile
	( cd .. ; tar czf stencil.tar.gz stencil/ )

stencil_mpi_iallreduce: stencil_mpi_iallreduce.c
	$(MPICC) $(CFLAGS) $< $(LDLIBS) -o $@
