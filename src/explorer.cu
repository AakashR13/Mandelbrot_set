// Real-time Mandelbrot explorer: CUDA renders straight into an OpenGL buffer.
//
// Usage: mandelbrot_explorer [--width 1280] [--height 720] [--frames N --screenshot FILE]
//   --frames N --screenshot FILE  render N frames, save the last one, print timings and exit
//
// Controls: drag to pan, wheel to zoom at the cursor, +/- iterations, 1/2 fractal,
// p precision (auto/float/double), s screenshot, r reset, Esc quit.
//
// On hybrid laptops OpenGL may run on the integrated GPU, where CUDA can't share
// buffers with it. The explorer then copies each frame through host memory instead.
// `make explore` asks for the NVIDIA GPU (PRIME offload) so the direct path works.

#include <GL/glew.h>
#include <GL/freeglut.h>
#include <cuda_gl_interop.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "gpu_utils.cuh"
#include "render.cuh"
#include "save_image.h"

namespace {

View view;
Precision prec = Precision::Auto;
bool last_used_float = true;

GLuint pbo = 0, tex = 0;
cudaGraphicsResource* pbo_res = nullptr;
bool interop = false;
uchar4* d_fallback = nullptr;    // used when interop is unavailable
uchar4* h_fallback = nullptr;
cudaEvent_t ev0, ev1;

// Drag state
bool dragging = false;
int drag_x = 0, drag_y = 0;
double drag_cx = 0, drag_cy = 0;

// Stats
using Clock = std::chrono::steady_clock;
Clock::time_point title_time = Clock::now(), run_start;
int title_frames = 0;
double title_render_ms = 0;
int frames_target = 0, frames_done = 0;
double total_render_ms = 0;
std::string screenshot_path;

void reset_view() {
    const int w = view.width, h = view.height, p = view.power;
    view = View();
    view.width = w;
    view.height = h;
    view.power = p;
    if (p == 3) { view.cx = 0.0; view.scale = 3.0; }
}

void free_buffers() {
    if (pbo_res) { cudaGraphicsUnregisterResource(pbo_res); pbo_res = nullptr; }
    if (pbo) { glDeleteBuffers(1, &pbo); pbo = 0; }
    if (tex) { glDeleteTextures(1, &tex); tex = 0; }
    if (d_fallback) { cudaFree(d_fallback); d_fallback = nullptr; }
    if (h_fallback) { cudaFreeHost(h_fallback); h_fallback = nullptr; }
}

void alloc_buffers(int w, int h) {
    free_buffers();
    const size_t bytes = static_cast<size_t>(w) * h * sizeof(uchar4);

    glGenTextures(1, &tex);
    glBindTexture(GL_TEXTURE_2D, tex);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_NEAREST);
    glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_NEAREST);
    glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA8, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);

    glGenBuffers(1, &pbo);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
    glBufferData(GL_PIXEL_UNPACK_BUFFER, bytes, nullptr, GL_STREAM_DRAW);
    glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);

    interop = cudaGraphicsGLRegisterBuffer(&pbo_res, pbo, cudaGraphicsMapFlagsWriteDiscard) == cudaSuccess;
    if (!interop) {
        cudaGetLastError();   // clear the error
        pbo_res = nullptr;
        CUDA_CHECK(cudaMalloc(&d_fallback, bytes));
        CUDA_CHECK(cudaMallocHost(&h_fallback, bytes));
    }
}

void save_screenshot(const std::string& path) {
    const size_t n = static_cast<size_t>(view.width) * view.height;
    uchar4* d_shot;
    CUDA_CHECK(cudaMalloc(&d_shot, n * sizeof(uchar4)));
    render(d_shot, view, prec);
    std::vector<uchar4> shot(n);
    CUDA_CHECK(cudaMemcpy(shot.data(), d_shot, n * sizeof(uchar4), cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaFree(d_shot));
    save_rgba(reinterpret_cast<const uint8_t*>(shot.data()), view.width, view.height, path.c_str());
    std::printf("Saved %s\n", path.c_str());
}

void update_title(double render_ms) {
    title_frames++;
    title_render_ms += render_ms;
    const double elapsed = std::chrono::duration<double>(Clock::now() - title_time).count();
    if (elapsed < 0.5) return;
    char title[256];
    std::snprintf(title, sizeof(title),
                  "Mandelbrot explorer | %.0f fps | render %.2f ms | zoom %.2ex | %s | %d iterations | %s",
                  title_frames / elapsed, title_render_ms / title_frames, 3.4 / view.scale,
                  last_used_float ? "float" : "double", view.iter_max, interop ? "interop" : "host copy");
    glutSetWindowTitle(title);
    title_time = Clock::now();
    title_frames = 0;
    title_render_ms = 0;
}

void display() {
    // Render into the pixel buffer (directly, or through host memory)
    CUDA_CHECK(cudaEventRecord(ev0));
    if (interop) {
        uchar4* d_ptr;
        size_t size;
        CUDA_CHECK(cudaGraphicsMapResources(1, &pbo_res));
        CUDA_CHECK(cudaGraphicsResourceGetMappedPointer(reinterpret_cast<void**>(&d_ptr), &size, pbo_res));
        last_used_float = render(d_ptr, view, prec);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaGraphicsUnmapResources(1, &pbo_res));
    } else {
        last_used_float = render(d_fallback, view, prec);
        CUDA_CHECK(cudaEventRecord(ev1));
        CUDA_CHECK(cudaMemcpy(h_fallback, d_fallback,
                              static_cast<size_t>(view.width) * view.height * sizeof(uchar4), cudaMemcpyDeviceToHost));
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(ev1));
    float render_ms = 0;
    CUDA_CHECK(cudaEventElapsedTime(&render_ms, ev0, ev1));

    // Upload to the texture
    glBindTexture(GL_TEXTURE_2D, tex);
    if (interop) {
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, pbo);
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, view.width, view.height, GL_RGBA, GL_UNSIGNED_BYTE, nullptr);
        glBindBuffer(GL_PIXEL_UNPACK_BUFFER, 0);
    } else {
        glTexSubImage2D(GL_TEXTURE_2D, 0, 0, 0, view.width, view.height, GL_RGBA, GL_UNSIGNED_BYTE, h_fallback);
    }

    // Draw a full-window quad. Row 0 of the image is the top, so flip v.
    glClear(GL_COLOR_BUFFER_BIT);
    glEnable(GL_TEXTURE_2D);
    glBegin(GL_QUADS);
    glTexCoord2f(0, 1); glVertex2f(-1, -1);
    glTexCoord2f(1, 1); glVertex2f(1, -1);
    glTexCoord2f(1, 0); glVertex2f(1, 1);
    glTexCoord2f(0, 0); glVertex2f(-1, 1);
    glEnd();
    glDisable(GL_TEXTURE_2D);
    glutSwapBuffers();

    update_title(render_ms);

    if (frames_target > 0) {
        if (frames_done == 0) run_start = Clock::now();
        else total_render_ms += render_ms;   // skip the first frame (warm-up)
        if (++frames_done == frames_target) {
            const double secs = std::chrono::duration<double>(Clock::now() - run_start).count();
            std::printf("%d x %d, %s, %s: mean render %.2f ms, %.0f fps over %d frames\n",
                        view.width, view.height, interop ? "interop" : "host copy",
                        last_used_float ? "float" : "double",
                        total_render_ms / (frames_done - 1), (frames_done - 1) / secs, frames_done - 1);
            if (!screenshot_path.empty()) save_screenshot(screenshot_path);
            glutLeaveMainLoop();
        }
    }
}

void reshape(int w, int h) {
    if (w < 1 || h < 1) return;
    view.width = w;
    view.height = h;
    glViewport(0, 0, w, h);
    alloc_buffers(w, h);
}

// Zoom by `factor` keeping the point under the cursor fixed.
void zoom_at(int x, int y, double factor) {
    const double px = view.pixel();
    const double cur_x = view.cx + (x - 0.5 * view.width) * px;
    const double cur_y = view.cy - (y - 0.5 * view.height) * px;
    const double min_scale = 1e-13 * std::fmax(std::fmax(std::fabs(view.cx), std::fabs(view.cy)), 0.5);
    view.scale = std::fmin(std::fmax(view.scale * factor, min_scale), 8.0);
    const double npx = view.pixel();
    view.cx = cur_x - (x - 0.5 * view.width) * npx;
    view.cy = cur_y + (y - 0.5 * view.height) * npx;
}

void mouse(int button, int state, int x, int y) {
    if (button == GLUT_LEFT_BUTTON) {
        dragging = state == GLUT_DOWN;
        drag_x = x; drag_y = y;
        drag_cx = view.cx; drag_cy = view.cy;
    } else if ((button == 3 || button == 4) && state == GLUT_DOWN) {
        zoom_at(x, y, button == 3 ? 0.8 : 1.25);   // wheel reported as buttons 3/4
    }
}

void wheel(int, int dir, int x, int y) { zoom_at(x, y, dir > 0 ? 0.8 : 1.25); }

void motion(int x, int y) {
    if (!dragging) return;
    const double px = view.pixel();
    view.cx = drag_cx - (x - drag_x) * px;
    view.cy = drag_cy + (y - drag_y) * px;
}

void keyboard(unsigned char key, int, int) {
    switch (key) {
        case '+': case '=': view.iter_max = std::min(20000, static_cast<int>(view.iter_max * 1.25)); break;
        case '-': view.iter_max = std::max(50, static_cast<int>(view.iter_max / 1.25)); break;
        case '1': view.power = 2; reset_view(); break;
        case '2': view.power = 3; reset_view(); break;
        case 'p': prec = prec == Precision::Auto ? Precision::Float
                       : prec == Precision::Float ? Precision::Double : Precision::Auto;
                  std::printf("Precision: %s\n", prec == Precision::Auto ? "auto" : prec == Precision::Float ? "float" : "double");
                  break;
        case 's': {
            static int shot = 0;
            char name[64];
            std::snprintf(name, sizeof(name), "explorer_%03d.png", shot++);
            save_screenshot(name);
            break;
        }
        case 'r': reset_view(); break;
        case 27: glutLeaveMainLoop(); break;
    }
}

}  // namespace

int main(int argc, char** argv) {
    int width = 1280, height = 720;
    glutInit(&argc, argv);
    for (int i = 1; i < argc; i++) {
        auto next = [&]() -> const char* {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", argv[i]); std::exit(1); }
            return argv[++i];
        };
        if      (!std::strcmp(argv[i], "--width"))      width = std::atoi(next());
        else if (!std::strcmp(argv[i], "--height"))     height = std::atoi(next());
        else if (!std::strcmp(argv[i], "--frames"))     frames_target = std::atoi(next());
        else if (!std::strcmp(argv[i], "--screenshot")) screenshot_path = next();
        else {
            std::fprintf(stderr, "Usage: mandelbrot_explorer [--width W] [--height H] [--frames N --screenshot FILE]\n");
            return 1;
        }
    }

    glutInitDisplayMode(GLUT_RGBA | GLUT_DOUBLE);
    glutInitWindowSize(width, height);
    glutCreateWindow("Mandelbrot explorer");
    glutSetOption(GLUT_ACTION_ON_WINDOW_CLOSE, GLUT_ACTION_GLUTMAINLOOP_RETURNS);
    if (glewInit() != GLEW_OK) {
        std::fprintf(stderr, "Failed to initialise GLEW\n");
        return 1;
    }
    std::printf("OpenGL renderer: %s\n", glGetString(GL_RENDERER));

    CUDA_CHECK(cudaEventCreate(&ev0));
    CUDA_CHECK(cudaEventCreate(&ev1));
    view.width = width;
    view.height = height;
    alloc_buffers(width, height);
    std::printf("Display path: %s\n", interop ? "CUDA-OpenGL interop" : "host copy (interop unavailable)");
    if (frames_target == 0)
        std::printf("Drag to pan, wheel to zoom, +/- iterations, 1/2 fractal, p precision, s screenshot, r reset, Esc quit\n");

    glutDisplayFunc(display);
    glutIdleFunc([] { glutPostRedisplay(); });
    glutReshapeFunc(reshape);
    glutMouseFunc(mouse);
    glutMouseWheelFunc(wheel);
    glutMotionFunc(motion);
    glutKeyboardFunc(keyboard);
    glutMainLoop();

    free_buffers();
    return 0;
}
