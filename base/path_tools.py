"""统一项目路径工具：任何启动位置都能拿到工程根目录的绝对路径。"""

import os


def get_project_root() -> str:
    current_file = os.path.abspath(__file__)
    current_dir = os.path.dirname(current_file)
    return os.path.dirname(current_dir)


def get_abs_path(relative_path: str) -> str:
    if os.path.isabs(relative_path):
        return relative_path
    return os.path.join(get_project_root(), relative_path)


if __name__ == "__main__":
    print(get_project_root())
    print(get_abs_path("base/path_tools.py"))
