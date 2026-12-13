import os
import logging
import sys
import datetime
import codecs
from torch.utils.tensorboard import SummaryWriter

def detect_encoding(file_path):

    encodings = ['utf-8', 'gbk', 'gb2312', 'gb18030', 'latin1']

    if not os.path.exists(file_path):
        return 'utf-8'

    for encoding in encodings:
        try:
            with codecs.open(file_path, 'r', encoding=encoding) as f:
                f.read()
                return encoding
        except UnicodeDecodeError:
            continue

    return 'utf-8'

def setup_logger(args):

    if not os.path.exists('logs'):
        os.makedirs('logs')

    if isinstance(args.source, list):
        source_str = '[' + '_'.join(args.source) + ']'
    else:
        source_str = args.source

    log_filename = f"logs/{args.net}{source_str}To{args.target}_seed{args.seed}.txt"

    file_encoding = detect_encoding(log_filename)
    print(f"检测到文件编码: {file_encoding}")

    try:
        with codecs.open(log_filename, 'a', encoding=file_encoding) as f:
            current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            f.write("\n\n")
            f.write("=" * 80 + "\n")
            f.write(f"开始新的运行会话: {current_time}\n")
            f.write("=" * 80 + "\n")
    except Exception as e:
        print(f"写入文件出错: {e}")
        print(f"尝试使用其他编码...")

        for encoding in ['utf-8', 'gbk', 'gb2312', 'latin1']:
            if encoding != file_encoding:
                try:
                    with codecs.open(log_filename, 'a', encoding=encoding) as f:
                        current_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        f.write("\n\n")
                        f.write("=" * 80 + "\n")
                        f.write(f"开始新的运行会话: {current_time}\n")
                        f.write("=" * 80 + "\n")
                    file_encoding = encoding
                    print(f"成功使用编码: {file_encoding}")
                    break
                except Exception:
                    continue

    logger = logging.getLogger('experiment_logger')

    if logger.handlers:
        logger.handlers.clear()
    logger.setLevel(logging.INFO)

    logger.propagate = False

    try:
        file_handler = logging.FileHandler(log_filename, mode='a', encoding=file_encoding)
        file_handler.setLevel(logging.INFO)
    except Exception as e:
        print(f"创建日志处理器出错: {e}")

        log_filename = f"logs/temp_{args.net}_log.txt"
        try:
            file_handler = logging.FileHandler(log_filename, mode='a', encoding='utf-8')
        except:

            file_handler = logging.FileHandler(log_filename, mode='a')
        file_handler.setLevel(logging.INFO)

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)

    time_formatter = logging.Formatter('%(asctime)s - %(message)s')

    file_handler.setFormatter(time_formatter)
    console_handler.setFormatter(time_formatter)

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

    logger.info("=" * 80)
    logger.info(f"新的运行会话开始于 {current_time} (文件编码: {file_encoding})")
    logger.info("=" * 80)

    for handler in logger.handlers:
        handler.flush()

    return logger

def setup_tensorboard(args):

    if not os.path.exists('runs'):
        os.makedirs('runs')

    if isinstance(args.source, list):
        source_str = '[' + '_'.join(args.source) + ']'
    else:
        source_str = args.source

    current_time = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    writer = SummaryWriter(f'runs/{args.net}{source_str}To{args.target}_seed{args.seed}_{current_time}')

    return writer
