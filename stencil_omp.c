
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#include <time.h>

#define STENCIL_SIZE 30

typedef float stencil_t;

/** conduction coeff used in computation */
static const stencil_t alpha = 0.02;

/** threshold for convergence */
static const stencil_t epsilon = 0.0001;

/** max number of steps */
static int stencil_max_steps = 100000;

static stencil_t *restrict values = NULL;
static stencil_t *restrict prev_values = NULL;

static int size_x = STENCIL_SIZE;
static int size_y = STENCIL_SIZE;

/** init stencil values to 0, borders to non-zero */
static void stencil_init(void)
{
  values = malloc(size_x * size_y * sizeof(stencil_t));
  prev_values = malloc(size_x * size_y * sizeof(stencil_t));
  int x, y;
  /* first-touch : chaque thread initialise ses propres lignes (même répartition que stencil_step) */
#pragma omp parallel for schedule(static)
  for (int j = 0; j < size_y; j++)
  {
    for (int i = 0; i < size_x; i++)
    {
      values[i + size_x * j] = 0.0;
      prev_values[i + size_x * j] = 0.0;
    }
  }

  for (x = 0; x < size_x; x++)
  {
    values[x + size_x * 0] = x;
    values[x + size_x * (size_y - 1)] = size_x - x - 1;
  }
  for (y = 0; y < size_y; y++)
  {
    values[0 + size_x * y] = y;
    values[size_x - 1 + size_x * y] = size_y - y - 1;
  }
  memcpy(prev_values, values, size_x * size_y * sizeof(stencil_t));
}

static void stencil_free(void)
{
  free(values);
  free(prev_values);
}

/** display a (part of) the stencil values */
static void stencil_display(int x0, int x1, int y0, int y1)
{
  int x, y;
  for (y = y0; y <= y1; y++)
  {
    for (x = x0; x <= x1; x++)
    {
      printf("%8.5g ", values[x + size_x * y]);
    }
    printf("\n");
  }
}

static void stencil_save(void)
{
  const char *filename = "stencil.pgm";
  fprintf(stderr, "# saving to file %s...\n", filename);
  FILE *fp = fopen(filename, "wb");
  if (!fp)
  {
    perror("Failed to open file");
  }
  fprintf(fp, "P5\n%d %d\n255\n", size_x, size_y);
  const stencil_t dynamic_range = (size_x > size_y) ? size_x : size_y;
  int x, y;
  for (y = 0; y < size_y; y++)
  {
    for (x = 0; x < size_x; x++)
    {
      uint8_t gray = (uint8_t)(255.0 * (values[x + size_x * y] / dynamic_range));
      fwrite(&gray, sizeof(uint8_t), 1, fp);
    }
  }
  fclose(fp);
}

/** compute the next stencil step; if check==0 the convergence test is skipped (returns 0) */
static int stencil_step(int check)
{
  int convergence = 1;
  /* switch buffers */
  stencil_t *tmp = prev_values;
  prev_values = values;
  values = tmp;

  if (check)
  {
    /* version avec test de convergence */
#pragma omp parallel for schedule(static) reduction(& : convergence)
    for (int y = 1; y < size_y - 1; y++)
    {
      for (int x = 1; x < size_x - 1; x++)
      {
        values[x + size_x * y] =
            alpha * (prev_values[x - 1 + size_x * y] +
                     prev_values[x + 1 + size_x * y] +
                     prev_values[x + size_x * (y - 1)] +
                     prev_values[x + size_x * (y + 1)]) +
            (1.0 - 4.0 * alpha) * prev_values[x + size_x * y];
        const int c = (fabs(prev_values[x + size_x * y] - values[x + size_x * y]) <= epsilon);
        convergence &= c;
      }
    }
    return convergence;
  }

  /* version sans test : juste le calcul, pas de reduction */
#pragma omp parallel for schedule(static)
  for (int y = 1; y < size_y - 1; y++)
  {
    for (int x = 1; x < size_x - 1; x++)
    {
      values[x + size_x * y] =
          alpha * (prev_values[x - 1 + size_x * y] +
                   prev_values[x + 1 + size_x * y] +
                   prev_values[x + size_x * (y - 1)] +
                   prev_values[x + size_x * (y + 1)]) +
          (1.0 - 4.0 * alpha) * prev_values[x + size_x * y];
    }
  }
  return 0;
}

int main(int argc, char **argv)
{

  /* read grid size from command line, default is STENCIL_SIZE */

  if (argc > 1)
  {
    size_x = atoi(argv[1]);
    size_y = size_x;
  }

  if (argc > 2)
  {
    stencil_max_steps = atoi(argv[2]);
  }
  int check_every = 1; /* K : on teste la convergence tous les K pas */
  if (argc > 3)
  {
    check_every = atoi(argv[3]);
  }
  stencil_init();
  printf("# init:\n");
  if (size_x <= STENCIL_SIZE)
    stencil_display(0, size_x - 1, 0, size_y - 1);

  struct timespec t1, t2;
  clock_gettime(CLOCK_MONOTONIC, &t1);
  int s;
  for (s = 0; s < stencil_max_steps; s++)
  {
    int convergence = stencil_step((s + 1) % check_every == 0);
    if (convergence)
    {
      break;
    }
  }
  clock_gettime(CLOCK_MONOTONIC, &t2);
  const double t_usec = (t2.tv_sec - t1.tv_sec) * 1000000.0 + (t2.tv_nsec - t1.tv_nsec) / 1000.0;
  printf("# steps = %d\n", s);
  printf("# time = %g usecs.\n", t_usec);
  printf("# gflops = %g\n", (6.0 * size_x * size_y * s) / (t_usec * 1000));
  if (size_x <= STENCIL_SIZE)
    stencil_display(0, size_x - 1, 0, size_y - 1);
  stencil_save();
  stencil_free();

  return 0;
}
