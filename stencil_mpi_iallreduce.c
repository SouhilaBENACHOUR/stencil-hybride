
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>
#include <mpi.h>

#define STENCIL_SIZE 30

typedef float stencil_t;

/** conduction coeff used in computation */
static const stencil_t alpha = 0.02;

/** threshold for convergence */
static const stencil_t epsilon = 0.0001;

/** max number of steps */
static int stencil_max_steps = 100000;

/** local blocks (with a one-cell halo all around) */
static stencil_t*restrict values = NULL;
static stencil_t*restrict prev_values = NULL;

/** global grid size (including the fixed borders) */
static int size_x = STENCIL_SIZE;
static int size_y = STENCIL_SIZE;

/** MPI rank of this process and total number of processes */
static int rank = 0;
static int nprocs = 1;

/** cartesian communicator and process grid */
static MPI_Comm cart_comm;
static int dims[2] = { 0, 0 };
static int coords[2] = { 0, 0 };
/** neighbor ranks (MPI_PROC_NULL on the domain border) */
static int west, east, north, south;
/** local block size (interior cells only) and offset in the global interior */
static int lx, ly;
static int off_x, off_y;
/** width of a local row, halo included */
static int w;
/** datatypes for one halo row and one halo column */
static MPI_Datatype row_type, col_type;
/** time spent in halo exchange and in the convergence reduction */
static double t_halo = 0.0, t_reduce = 0.0;
/** non-blocking convergence reduction: buffers must stay valid until MPI_Wait */
static int conv_local = 0, conv_global = 0;
static MPI_Request red_req = MPI_REQUEST_NULL;

/** index of local cell (i, j); halo cells are i = 0, i = lx + 1, j = 0, j = ly + 1 */
#define LOC(i, j) ((i) + w * (j))

/** split n cells into p blocks; return size and offset of block c */
static void block_split(int n, int p, int c, int*size, int*offset)
{
  const int base = n / p;
  const int rest = n % p;
  *size = base + (c < rest ? 1 : 0);
  *offset = c * base + (c < rest ? c : rest);
}

/** create the 2D process grid, find neighbors, local block and halo datatypes */
static void stencil_mpi_setup(void)
{
  int periods[2] = { 0, 0 };
  MPI_Dims_create(nprocs, 2, dims);
  MPI_Cart_create(MPI_COMM_WORLD, 2, dims, periods, 0, &cart_comm);
  MPI_Comm_rank(cart_comm, &rank);
  MPI_Cart_coords(cart_comm, rank, 2, coords);
  /* direction 0 = x (west/east), direction 1 = y (north/south) */
  MPI_Cart_shift(cart_comm, 0, 1, &west, &east);
  MPI_Cart_shift(cart_comm, 1, 1, &north, &south);
  /* the fixed global borders are not distributed, only the interior */
  block_split(size_x - 2, dims[0], coords[0], &lx, &off_x);
  block_split(size_y - 2, dims[1], coords[1], &ly, &off_y);
  w = lx + 2;
  /* a row is lx contiguous floats */
  MPI_Type_contiguous(lx, MPI_FLOAT, &row_type);
  MPI_Type_commit(&row_type);
  /* a column is ly floats, each one a full local row (w floats) apart */
  MPI_Type_vector(ly, 1, w, MPI_FLOAT, &col_type);
  MPI_Type_commit(&col_type);
  if(size_x <= STENCIL_SIZE)
    printf("# rank %d: coords (%d,%d) in grid %dx%d, block %dx%d at offset (%d,%d), W=%d E=%d N=%d S=%d\n",
           rank, coords[0], coords[1], dims[0], dims[1], lx, ly, off_x, off_y,
           west, east, north, south);
}

/** initial value of global cell (gx, gy): 0 inside, non-zero on the borders */
static stencil_t init_value(int gx, int gy)
{
  stencil_t v = 0.0;
  if(gy == 0)
    v = gx;
  if(gy == size_y - 1)
    v = size_x - gx - 1;
  if(gx == 0)
    v = gy;
  if(gx == size_x - 1)
    v = size_y - gy - 1;
  return v;
}

/** init local block, halo included, from global coordinates */
static void stencil_init(void)
{
  const int n = (lx + 2) * (ly + 2);
  values = malloc(n * sizeof(stencil_t));
  prev_values = malloc(n * sizeof(stencil_t));
  int i, j;
  for(j = 0; j < ly + 2; j++)
    {
      for(i = 0; i < lx + 2; i++)
        {
          /* local interior starts at 1, global interior starts at 1 too */
          values[LOC(i, j)] = init_value(off_x + i, off_y + j);
        }
    }
  memcpy(prev_values, values, n * sizeof(stencil_t));
}

static void stencil_free(void)
{
  free(values);
  free(prev_values);
  MPI_Type_free(&row_type);
  MPI_Type_free(&col_type);
}

/** start non-blocking halo exchange of buffer v; 8 requests are returned in req */
static void stencil_halo_start(stencil_t*v, MPI_Request req[8])
{
  /* post receives first, so that incoming messages find their buffer ready */
  MPI_Irecv(&v[LOC(1, ly + 1)], 1, row_type, south, 0, cart_comm, &req[0]);
  MPI_Irecv(&v[LOC(1, 0)],      1, row_type, north, 1, cart_comm, &req[1]);
  MPI_Irecv(&v[LOC(lx + 1, 1)], 1, col_type, east,  2, cart_comm, &req[2]);
  MPI_Irecv(&v[LOC(0, 1)],      1, col_type, west,  3, cart_comm, &req[3]);
  /* then send our own borders */
  MPI_Isend(&v[LOC(1, 1)],      1, row_type, north, 0, cart_comm, &req[4]);
  MPI_Isend(&v[LOC(1, ly)],     1, row_type, south, 1, cart_comm, &req[5]);
  MPI_Isend(&v[LOC(1, 1)],      1, col_type, west,  2, cart_comm, &req[6]);
  MPI_Isend(&v[LOC(lx, 1)],     1, col_type, east,  3, cart_comm, &req[7]);
}

/** gather the whole grid on rank 0 (returns NULL on other ranks) */
static stencil_t*stencil_gather(void)
{
  const int n = size_x * size_y;
  stencil_t*local = calloc(n, sizeof(stencil_t));
  stencil_t*global = (rank == 0) ? malloc(n * sizeof(stencil_t)) : NULL;
  int i, j;
  /* each rank writes its interior cells at their global place, zeros elsewhere */
  for(j = 1; j <= ly; j++)
    for(i = 1; i <= lx; i++)
      local[(off_x + i) + size_x * (off_y + j)] = values[LOC(i, j)];
  MPI_Reduce(local, global, n, MPI_FLOAT, MPI_SUM, 0, cart_comm);
  free(local);
  if(rank == 0)
    {
      /* the fixed borders are not owned by anyone: rebuild them */
      for(i = 0; i < size_x; i++)
        {
          global[i] = init_value(i, 0);
          global[i + size_x * (size_y - 1)] = init_value(i, size_y - 1);
        }
      for(j = 0; j < size_y; j++)
        {
          global[size_x * j] = init_value(0, j);
          global[size_x - 1 + size_x * j] = init_value(size_x - 1, j);
        }
    }
  return global;
}

/** display a (part of) the global grid g */
static void stencil_display(const stencil_t*g, int x0, int x1, int y0, int y1)
{
  int x, y;
  for(y = y0; y <= y1; y++)
    {
      for(x = x0; x <= x1; x++)
        {
          printf("%8.5g ", g[x + size_x * y]);
        }
      printf("\n");
    }
}

static void stencil_save(const stencil_t*g)
{
  const char*filename = "stencil.pgm";
  fprintf(stderr, "# saving to file %s...\n", filename);
  FILE*fp = fopen(filename, "wb");
  if(!fp)
    {
      perror("Failed to open file");
      return;
    }
  fprintf(fp, "P5\n%d %d\n255\n", size_x, size_y);
  const stencil_t dynamic_range = (size_x > size_y) ? size_x : size_y;
  int x, y;
  for(y = 0; y < size_y; y++)
    {
      for(x = 0; x < size_x; x++)
        {
          uint8_t gray = (uint8_t)( 255.0 * (g[x + size_x * y] / dynamic_range));
          fwrite(&gray, sizeof(uint8_t), 1, fp);
        }
    }
  fclose(fp);
}

/** update local cells (i, j) for i0 <= i <= i1 and j0 <= j <= j1; return 1 if all converged */
static int stencil_update(int i0, int i1, int j0, int j1)
{
  int convergence = 1;
  int i, j;
  for(j = j0; j <= j1; j++)
    {
      for(i = i0; i <= i1; i++)
        {
          values[LOC(i, j)] =
            alpha * ( prev_values[LOC(i - 1, j)] +
                      prev_values[LOC(i + 1, j)] +
                      prev_values[LOC(i, j - 1)] +
                      prev_values[LOC(i, j + 1)]) +
            (1.0 - 4.0 * alpha) * prev_values[LOC(i, j)];
          const int c = (fabs(prev_values[LOC(i, j)] - values[LOC(i, j)]) <= epsilon);
          convergence &= c;
        }
    }
  return convergence;
}

/** compute the next stencil step, return 1 if this rank has converged (local test only) */
static int stencil_step(void)
{
  int convergence = 1;
  MPI_Request req[8];
  /* switch buffers */
  stencil_t*tmp = prev_values;
  prev_values = values;
  values = tmp;
  /* 1. start the halo exchange, without waiting */
  double t0 = MPI_Wtime();
  stencil_halo_start(prev_values, req);
  t_halo += MPI_Wtime() - t0;
  /* 2. meanwhile, compute the inner cells: they only read local data, never the halo */
  convergence &= stencil_update(2, lx - 1, 2, ly - 1);
  /* 3. wait for the halos */
  t0 = MPI_Wtime();
  MPI_Waitall(8, req, MPI_STATUSES_IGNORE);
  t_halo += MPI_Wtime() - t0;
  /* 4. compute the cells next to the halo: first and last rows, then first and last columns */
  convergence &= stencil_update(1, lx, 1, 1);
  convergence &= stencil_update(1, lx, ly, ly);
  convergence &= stencil_update(1, 1, 2, ly - 1);
  convergence &= stencil_update(lx, lx, 2, ly - 1);
  return convergence;
}

int main(int argc, char**argv)
{
  MPI_Init(&argc, &argv);
  MPI_Comm_rank(MPI_COMM_WORLD, &rank);
  MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
  /* read grid size from command line, default is STENCIL_SIZE */
  if(argc > 1)
    {
      size_x = atoi(argv[1]);
      size_y = size_x;
    }
  /* optional max number of steps, useful for benchmarks on large grids */
  if(argc > 2)
    {
      stencil_max_steps = atoi(argv[2]);
    }
  stencil_mpi_setup();
  stencil_init();

  /* all ranks start the timer together */
  MPI_Barrier(cart_comm);
  const double t1 = MPI_Wtime();
  int s;
  for(s = 0; s < stencil_max_steps; s++)
    {
      const int local_convergence = stencil_step();
      /* the reduction started at the previous step is finished only now:
         we learn at step s whether step s - 1 had converged (one step late) */
      if(red_req != MPI_REQUEST_NULL)
        {
          const double tr = MPI_Wtime();
          MPI_Wait(&red_req, MPI_STATUS_IGNORE);
          t_reduce += MPI_Wtime() - tr;
          if(conv_global)
            {
              break;
            }
        }
      /* start the reduction of this step, it will complete during the next step */
      conv_local = local_convergence;
      const double tr = MPI_Wtime();
      MPI_Iallreduce(&conv_local, &conv_global, 1, MPI_INT, MPI_LAND, cart_comm, &red_req);
      t_reduce += MPI_Wtime() - tr;
    }
  /* a reduction may still be pending if we stopped on stencil_max_steps */
  if(red_req != MPI_REQUEST_NULL)
    MPI_Wait(&red_req, MPI_STATUS_IGNORE);
  /* wait for the slowest rank before stopping the timer */
  MPI_Barrier(cart_comm);
  const double t_usec = (MPI_Wtime() - t1) * 1000000.0;
  if(rank == 0)
    {
      printf("# procs = %d (grid %dx%d)\n", nprocs, dims[0], dims[1]);
      printf("# steps = %d\n", s);
      printf("# time = %g usecs.\n", t_usec);
      printf("# gflops = %g\n", (6.0 * size_x * size_y * s) / (t_usec * 1000));
    }
  /* time spent in communications by the slowest rank */
  double t_comm[2] = { t_halo, t_reduce }, t_comm_max[2];
  MPI_Reduce(t_comm, t_comm_max, 2, MPI_DOUBLE, MPI_MAX, 0, cart_comm);
  if(rank == 0)
    {
      printf("# t_halo = %g usecs.\n", t_comm_max[0] * 1000000.0);
      printf("# t_reduce = %g usecs.\n", t_comm_max[1] * 1000000.0);
    }
  /* gathering the whole grid is only for checking: skip it for large grids */
  if(size_x <= 1000)
    {
      stencil_t*g = stencil_gather();
      if(rank == 0)
        {
          double checksum = 0.0;
          int k;
          for(k = 0; k < size_x * size_y; k++)
            checksum += g[k];
          printf("# checksum = %.10g\n", checksum);
          if(size_x <= STENCIL_SIZE)
            stencil_display(g, 0, size_x - 1, 0, size_y - 1);
          stencil_save(g);
          free(g);
        }
    }
  stencil_free();

  MPI_Comm_free(&cart_comm);
  MPI_Finalize();
  return 0;
}
