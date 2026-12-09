# -*- coding: utf-8 -*-
import os

import torch


def get_workspace():
    cur_path = os.path.abspath(__file__)
    return os.path.dirname(os.path.dirname(cur_path))


ws = get_workspace()


def gather(consts: torch.Tensor, t: torch.Tensor):
    c = consts.gather(-1, t)
    return c.reshape(-1, 1, 1, 1)


def dir_check(path):
    directory = path if os.path.isdir(path) else os.path.split(path)[0]
    if not os.path.exists(directory):
        os.makedirs(directory)
    return path


class Logger(object):
    def __init__(self):
        import sys
        self.terminal = sys.stdout
        self.file = None
        self.message_buffer = ''

    def open(self, file, mode=None):
        if mode is None:
            mode = 'w'
        self.file = open(file, mode)

    def write(self, message, is_terminal=True, is_file=True):
        if '\r' in message:
            is_file = False

        if is_terminal:
            self.terminal.write(message)
            self.terminal.flush()
        if is_file:
            self.file.write(message)
            self.file.flush()

    def write_message_buffer(self):
        self.write(self.message_buffer, is_terminal=False)
        self.message_buffer = ''
