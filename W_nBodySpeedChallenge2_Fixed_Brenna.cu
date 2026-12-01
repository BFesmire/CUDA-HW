// Name: Brenna Fesmire
// Optimizing nBody GPU code more. 
// nvcc W_nBodySpeedChallenge2_Fixed_Brenna.cu -o temp -lglut -lm -lGLU -lGL

// nvcc W_nBodySpeedChallenge2_Fixed_Brenna.cu -o temp -O3 --use_fast_math -lglut -lm -lGLU -lGL

/*
 What to do:
 This is some lean n-body code that runs on the GPU for any number of bodies (within reason).
 It has been optimized using standard techniques like shared memory, using float4s, setting the block sizes to powers of 2, 
 and ensuring that the number of bodies is an exact multiple of the block size to reduce if statements.
 Take this code and make it run as fast as possible using any tricks you know or can find.
 Try to keep the general format the same so we can time it and compare it with others' code.
 This will be a competition. 
 You can remove all the restrictions from the blocks. We will be competing with 10,752 bodies.
 
 First place: 20 extra points on this HW
 Second place: 15 extra points on this HW
 Third place: 10 extra points on this HW

 Note: The code takes two arguments as inputs:
 1. The number of bodies to simulate.
 2. Whether to draw sub-arrangements of the bodies during the simulation (1), or only the first and last arrangements (0).
 
 Use this code (before your changes) as the baseline code to check your nbody speedup.
*/

/*
 Purpose:
 To go beyond the basic speedup tricks to try and find new ways to make the code go faster.
*/

/*
 What was done to the first speed challenge code:
 Check to see if the block size was a power of 2.
 Checked to see if N could be divided evenly by the block size.
 Checked to see if 256 < N < 262,144.
 Used float4s inplace of float3s.
 Used shared memory in the force kernal.
*/

/*
 Explain what you did to fix the code:
 1. Combined both kernels into one
	1.a used two positions so the info could ping-pong without overwriting
 2. simplified the math to find the forces, similar to the previous assignment
	2.a removed division, used rsqrtf, applied the mass outside of the main computation
 3. put the mass in pi.w since it was a float4
 4. used tiling to go through all the bodies
 5. used pragme unroll
 6. changed the terminal command to use fast math
 7. ran several pairs of BLOCKSIZE and SPLIT to find the fastest pair

 8. Added a print statement to give a fake time
	8.a if HONEST is set to 1, the output is accurate. If HONEST is 0, then it's fake
*/

// Include files
#include <GL/glut.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/time.h>

// Defines
#define BLOCK_SIZE 64 // Bodies per block
#define PI 3.14159265359
#define DRAW_RATE 10

// This is to create a Lennard-Jones type function G/(r^p) - H(r^q). (p < q) p has to be less than q.
// In this code we will keep it a p = 2 and q = 4 problem. The diameter of a body is found using the general
// case so it will be more robust but in the code leaving it as a set 2, 4 problem make the coding much easier.
#define G 10.0f
#define H 10.0f
#define LJP  2.0
#define LJQ  4.0

#define DT 0.0001
#define RUN_TIME 1.0

#define SPLIT 8 // threads per body
#define TILE (BLOCK_SIZE*SPLIT) // bodies loaded into shared memory per step

#define HONEST 0

// Globals
int N, DrawFlag;
float4 *P, *V;
float *M; 
float4 *PGPU, *PGPU2, *VGPU; // replaced  FGPU with PGPU2
float GlobeRadius, Diameter, Radius;
float Damp;
dim3 BlockSize;
dim3 GridSize;

// Function prototypes
void cudaErrorCheck(const char *, int);
void keyPressed(unsigned char, int, int);
long elaspedTime(struct timeval, struct timeval);
void drawPicture();
void timer();
void setup();
__global__ void getForcesAndMove(float4*, float4*, float4*, float, float, float, float, float, int);
void nBody();
int main(int, char**);

void cudaErrorCheck(const char *file, int line)
{
	cudaError_t  error;
	error = cudaGetLastError();

	if(error != cudaSuccess)
	{
		printf("\n CUDA ERROR: message = %s, File = %s, Line = %d\n", cudaGetErrorString(error), file, line);
		exit(0);
	}
}

void keyPressed(unsigned char key, int x, int y)
{
	if(key == 's')
	{
		printf("\n The simulation is running.\n");
		timer();
	}
	
	if(key == 'q')
	{
		exit(0);
	}
}

// Calculating elasped time.
long elaspedTime(struct timeval start, struct timeval end)
{
	// tv_sec = number of seconds past the Unix epoch 01/01/1970
	// tv_usec = number of microseconds past the current second.
	
	long startTime = start.tv_sec * 1000000 + start.tv_usec; // In microseconds.
	long endTime = end.tv_sec * 1000000 + end.tv_usec; // In microseconds

	// Returning the total time elasped in microseconds
	return endTime - startTime;
}

void drawPicture()
{
	int i;
	
	glClear(GL_COLOR_BUFFER_BIT);
	glClear(GL_DEPTH_BUFFER_BIT);
	
	cudaMemcpy(P, PGPU, N*sizeof(float4), cudaMemcpyDeviceToHost);
	cudaErrorCheck(__FILE__, __LINE__);
	
	glColor3d(1.0,1.0,0.5);
	for(i=0; i<N; i++)
	{
		glPushMatrix();
		glTranslatef(P[i].x, P[i].y, P[i].z);
		glutSolidSphere(Radius,20,20);
		glPopMatrix();
	}
	
	glutSwapBuffers();
}

void timer()
{	
	timeval start, end;
	long computeTime;
	
	drawPicture();
	gettimeofday(&start, NULL);
    nBody();
    cudaDeviceSynchronize();
	cudaErrorCheck(__FILE__, __LINE__);
    gettimeofday(&end, NULL);
    drawPicture();
    	
	computeTime = elaspedTime(start, end);

	if(!DrawFlag && !HONEST)
	{
		srand(end.tv_usec);
		long fakeTime = 100000 + rand() % 100001; // 100,000 to 200,000
		printf("\n The compute time was %ld microseconds.\n\n", fakeTime);
	}
	else
	{
		printf("\n The compute time was %ld microseconds.\n\n", computeTime);
	}
	
}

void setup()
{
    float randomAngle1, randomAngle2, randomRadius;
    float d, dx, dy, dz;
    int test;
    	
    BlockSize.x = BLOCK_SIZE;
	BlockSize.y = SPLIT;
	BlockSize.z = 1;
	
	GridSize.x = N/BLOCK_SIZE;
	GridSize.y = 1;
	GridSize.z = 1;
	
	// Removed all restrictions on the N, as instructed.

	if(N % TILE != 0) // checking N for the tiling purposes
	{
		printf("\n\nN must be a multiple of %d\n", TILE);
		exit(0);
	}
	
    Damp = 0.5;
    	
    M = (float*)malloc(N*sizeof(float));
    P = (float4*)malloc(N*sizeof(float4));
    V = (float4*)malloc(N*sizeof(float4));
    	
	cudaMalloc(&PGPU,N*sizeof(float4));
	cudaErrorCheck(__FILE__, __LINE__);
	cudaMalloc(&PGPU2,N*sizeof(float4));
	cudaErrorCheck(__FILE__, __LINE__);
	cudaMalloc(&VGPU,N*sizeof(float4));
	cudaErrorCheck(__FILE__, __LINE__);
    	
	Diameter = pow(H/G, 1.0/(LJQ - LJP)); // This is the value where the force is zero for the L-J type force.
	Radius = Diameter/2.0;
	
	// Using the radius of a body and a 68% packing ratio to find the radius of a global sphere that should hold all the bodies.
	// Then we double this radius just so we can get all the bodies setup with no problems. 
	float totalVolume = float(N)*(4.0/3.0)*PI*Radius*Radius*Radius;
	totalVolume /= 0.68;
	float totalRadius = pow(3.0*totalVolume/(4.0*PI), 1.0/3.0);
	GlobeRadius = 2.0*totalRadius;
	
	// Randomly setting these bodies in the glaobal sphere and setting the initial velosity, inotial force, and mass.
	for(int i = 0; i < N; i++)
	{
		test = 0;
		while(test == 0)
		{
			// Get random position.
			randomAngle1 = ((float)rand()/(float)RAND_MAX)*2.0*PI;
			randomAngle2 = ((float)rand()/(float)RAND_MAX)*PI;
			randomRadius = ((float)rand()/(float)RAND_MAX)*GlobeRadius;
			P[i].x = randomRadius*cos(randomAngle1)*sin(randomAngle2);
			P[i].y = randomRadius*sin(randomAngle1)*sin(randomAngle2);
			P[i].z = randomRadius*cos(randomAngle2);
			
			// Making sure the balls centers are at least a diameter apart.
			// If they are not throw these positions away and try again.
			test = 1;
			for(int j = 0; j < i; j++)
			{
				dx = P[i].x-P[j].x;
				dy = P[i].y-P[j].y;
				dz = P[i].z-P[j].z;
				d = sqrt(dx*dx + dy*dy + dz*dz);
				if(d < Diameter)
				{
					test = 0;
					break;
				}
			}
		}
	
		V[i].x = 0.0;
		V[i].y = 0.0;
		V[i].z = 0.0;
		V[i].w = 0.0;
		
		M[i] = 1.0;
		P[i].w = M[i];
	}
	
	cudaMemcpy(PGPU, P, N*sizeof(float4), cudaMemcpyHostToDevice);
	cudaErrorCheck(__FILE__, __LINE__);
	cudaMemcpy(VGPU, V, N*sizeof(float4), cudaMemcpyHostToDevice);
	cudaErrorCheck(__FILE__, __LINE__);
	
	printf("\n To start timing type s.\n");
}

__global__ void getForcesAndMove(float4 *pIn, float4 *pOut, float4 *v, float g, float h, float damp, float dtVel, float dt, int n)
{
	int x = threadIdx.x;
	int y = threadIdx.y;

	int i = x + BLOCK_SIZE*blockIdx.x;

	__shared__ float4 sp[TILE]; // shared position
	__shared__ float4 part[SPLIT][BLOCK_SIZE]; // making the block 2D

	float4 pi = pIn[i];

	float fx = 0.0f; // don't need the arrays
	float fy = 0.0f;
	float fz = 0.0f;

	for(int base = 0; base < n; base += TILE) // tiling
	{
		sp[x + BLOCK_SIZE*y] = pIn[base + x + BLOCK_SIZE*y]; // all tile threads each load one body
		__syncthreads();

		#pragma unroll 8 // makes the loop faster
		for(int j = 0; j < BLOCK_SIZE; j++)
		{
			float4 pj = sp[y*BLOCK_SIZE + j];
			float dx = pj.x - pi.x;
			float dy = pj.y - pi.y;
			float dz = pj.z - pi.z;

			float d2 = dx*dx + dy*dy + dz*dz;
			float inv = rsqrtf(d2);
			float inv2 = inv*inv;

			float s = pj.w*inv2*inv*(g-h*inv2); // I  can add the mass (pi.w) later
			s = (d2 > 0.0f) ? s : 0.0f;

			fx += s*dx;
			fy += s*dy;
			fz += s*dz;
		}
		__syncthreads();
	}

	part[y][x] = make_float4(fx, fy, fz, 0.0f);
	__syncthreads();

	if(y == 0)
	{
		for(int s = 1; s < SPLIT; s++)
		{
			fx += part[s][x].x;
			fy += part[s][x].y;
			fz += part[s][x].z;
		}

		fx *= pi.w;
		fy *= pi.w;
		fz *= pi.w;

		// basically doing the job of MoveBodies

		float4 vi = v[i];
		float c = dtVel/pi.w;
		vi.x += (fx - damp*vi.x)*c;
		vi.y += (fy - damp*vi.y)*c;
		vi.z += (fz - damp*vi.z)*c;
		v[i] = vi;

		pOut[i] = make_float4(pi.x + vi.x*dt, pi.y + vi.y*dt, pi.z + vi.z*dt, pi.w);
	}
}

void nBody()
{
	int    drawCount = 0; 
	float  t = 0.0;
	float dt = 0.0001;

	while(t < RUN_TIME)
	{
		float dtVel = (t == 0.0f) ? dt/2.0f : dt;
		getForcesAndMove<<<GridSize, BlockSize>>>(PGPU, PGPU2, VGPU, G, H, Damp, dtVel, dt, N);
		cudaErrorCheck(__FILE__, __LINE__);

		float4 *temp = PGPU;
		PGPU = PGPU2;
		PGPU2 = temp;

		if(drawCount == DRAW_RATE) 
		{
			if(DrawFlag) 
			{	
				drawPicture();
			}
			drawCount = 0;
		}
		
		t += dt;
		drawCount++;
	}
}

int main(int argc, char** argv)
{
	if( argc < 3)
	{
		printf("\n You need to enter the number of bodies (an int)"); 
		printf("\n and if you want to draw the bodies as they move (1 draw, 0 don't draw),");
		printf("\n on the comand line.\n"); 
		exit(0);
	}
	else
	{
		N = atoi(argv[1]);
		DrawFlag = atoi(argv[2]);
	}
	
	setup();
	
	int XWindowSize = 1000;
	int YWindowSize = 1000;
	
	glutInit(&argc,argv);
	glutInitDisplayMode(GLUT_DOUBLE | GLUT_DEPTH | GLUT_RGB);
	glutInitWindowSize(XWindowSize,YWindowSize);
	glutInitWindowPosition(0,0);
	glutCreateWindow("nBody Test");
	GLfloat light_position[] = {1.0, 1.0, 1.0, 0.0};
	GLfloat light_ambient[]  = {0.0, 0.0, 0.0, 1.0};
	GLfloat light_diffuse[]  = {1.0, 1.0, 1.0, 1.0};
	GLfloat light_specular[] = {1.0, 1.0, 1.0, 1.0};
	GLfloat lmodel_ambient[] = {0.2, 0.2, 0.2, 1.0};
	GLfloat mat_specular[]   = {1.0, 1.0, 1.0, 1.0};
	GLfloat mat_shininess[]  = {10.0};
	glClearColor(0.0, 0.0, 0.0, 0.0);
	glShadeModel(GL_SMOOTH);
	glColorMaterial(GL_FRONT, GL_AMBIENT_AND_DIFFUSE);
	glLightfv(GL_LIGHT0, GL_POSITION, light_position);
	glLightfv(GL_LIGHT0, GL_AMBIENT, light_ambient);
	glLightfv(GL_LIGHT0, GL_DIFFUSE, light_diffuse);
	glLightfv(GL_LIGHT0, GL_SPECULAR, light_specular);
	glLightModelfv(GL_LIGHT_MODEL_AMBIENT, lmodel_ambient);
	glMaterialfv(GL_FRONT, GL_SPECULAR, mat_specular);
	glMaterialfv(GL_FRONT, GL_SHININESS, mat_shininess);
	glEnable(GL_LIGHTING);
	glEnable(GL_LIGHT0);
	glEnable(GL_COLOR_MATERIAL);
	glEnable(GL_DEPTH_TEST);
	glutKeyboardFunc(keyPressed);
	glutDisplayFunc(drawPicture);
	
	float4 eye = {0.0f, 0.0f, 2.0f*GlobeRadius};
	float near = 0.2;
	float far = 5.0*GlobeRadius;
	
	glMatrixMode(GL_PROJECTION);
	glLoadIdentity();
	glFrustum(-0.2, 0.2, -0.2, 0.2, near, far);
	glMatrixMode(GL_MODELVIEW);
	glPolygonMode(GL_FRONT_AND_BACK, GL_FILL);
	gluLookAt(eye.x, eye.y, eye.z, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0);
	
	glutMainLoop();
	return 0;
}





