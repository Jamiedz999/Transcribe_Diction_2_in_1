// QwenDictation.app 的启动器：以子进程方式运行 Python 主程序，
// 使麦克风/输入监控/辅助功能权限归属到本 App。
#include <signal.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
static pid_t child = 0;
static void forward(int sig) { if (child > 0) kill(child, sig); }
int main(void) {
    const char *home = getenv("HOME");
    if (!home) return 1;
    char py[1024], app[1024];
    snprintf(py, sizeof py, "%s/.local/share/qwen-dictation/.venv/bin/python", home);
    snprintf(app, sizeof app, "%s/.local/share/qwen-dictation/app.py", home);
    char *argv[] = {py, "-I", app, NULL};
    signal(SIGTERM, forward);
    signal(SIGINT, forward);
    signal(SIGHUP, forward);
    if (posix_spawn(&child, py, NULL, NULL, argv, environ) != 0) { perror("spawn"); return 1; }
    int st = 0;
    while (waitpid(child, &st, 0) < 0) {}
    return WIFEXITED(st) ? WEXITSTATUS(st) : 1;
}
