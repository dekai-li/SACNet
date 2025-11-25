import sys
import logging

# 尝试导入 curses 库。curses 是一个用于创建基于文本的用户界面的库，通常在类 Unix 系统（如 Linux 和 macOS）中使用。
# Windows 系统不支持该库，因此需要处理导入失败的情况。
try:
    import curses
except ImportError:
    curses = None  # 如果导入失败，设置 curses 为 None

# Python 版本兼容处理，区分 Python 2 和 Python 3 对字符串类型的处理。
bytes_type = bytes
if sys.version_info >= (3, ):
    # 在 Python 3 中，str 类型即为 Unicode 字符串，而在 Python 2 中，str 是字节串。
    unicode_type = str
    basestring_type = str  # Python 3 中，str 和 basestring 都是 str 类型。
    xrange = range  # Python 3 中，range 已经取代了 Python 2 的 xrange。
else:
    # Python 2 中，unicode 是 Unicode 字符串类型，basestring 是基础字符串类型（str 和 unicode 都是其子类）。
    unicode_type = unicode  # noqa
    basestring_type = basestring  # noqa

# 自定义日志格式化器，继承自 logging.Formatter，用于支持日志输出时的颜色显示。
class LogFormatter(logging.Formatter):
    # 默认的日志格式，包含颜色标记、日志级别、时间戳、模块名、行号以及日志消息。
    DEFAULT_FORMAT = '%(color)s[%(levelname)MelasChasma.1s %(asctime)s %(module)s:%(lineno)d]%(end_color)s %(message)s'
    DEFAULT_DATE_FORMAT = '%y%m%d %H:%M:%S' # 默认的日期格式。
    # 默认的颜色配置（不同日志级别对应不同的颜色）。
    DEFAULT_COLORS = {
        logging.DEBUG: 4,  # 蓝色
        logging.INFO: 2,  # 绿色
        logging.WARNING: 3,  # 黄色
        logging.ERROR: 1,  # 红色
    }

    def __init__(self,
                 color=True,  # 是否启用颜色输出
                 fmt=DEFAULT_FORMAT,  # 默认日志格式
                 datefmt=DEFAULT_DATE_FORMAT,  # 默认日期格式
                 colors=DEFAULT_COLORS):  # 默认颜色配置
        # 初始化父类的格式化器，设置日期格式
        logging.Formatter.__init__(self, datefmt=datefmt)
        self._fmt = fmt  # 设置日志的输出格式
        # 颜色字典，用于存储不同日志级别对应的颜色代码
        self._colors = {}
        # 如果需要颜色，并且标准错误流（stderr）支持颜色，则初始化颜色
        if color and _stderr_supports_color():
            # 获取设置前景色的控制命令（不同终端实现不同）
            fg_color = (curses.tigetstr("setaf") or curses.tigetstr("setf") or "")
            if (3, 0) < sys.version_info < (3, 2, 3):
                # 如果是 Python 3.x 版本，确保颜色控制命令为 ASCII 编码
                fg_color = unicode_type(fg_color, "ascii")
            # 遍历日志级别与颜色字典，设置每个日志级别的颜色代码
            for levelno, code in colors.items():
                # `curses.tparm` 用来设置颜色代码
                self._colors[levelno] = unicode_type(curses.tparm(fg_color, code), "ascii")
            # 重置颜色设置，确保输出结束后恢复到默认颜色
            self._normal = unicode_type(curses.tigetstr("sgr0"), "ascii")
        else:
            # 如果不使用颜色，设置为默认空字符串
            self._normal = ''

    def format(self, record):
        try:
            # 获取日志消息内容
            message = record.getMessage()
            # 确保消息内容为字符串类型
            assert isinstance(message, basestring_type)
            # 将消息转换为安全的 Unicode 格式
            record.message = _safe_unicode(message)
        except Exception as e:
            # 如果消息内容格式化失败，生成一个错误消息
            record.message = "Bad message (%r): %r" % (e, record.__dict__)

        # 获取日志时间，并按自定义格式格式化
        record.asctime = self.formatTime(record, self.datefmt)

        # 根据日志级别设置颜色
        if record.levelno in self._colors:
            record.color = self._colors[record.levelno]
            record.end_color = self._normal
        else:
            # 如果没有指定颜色，则不使用颜色
            record.color = record.end_color = ''

        # 格式化日志内容，插入颜色等信息
        formatted = self._fmt % record.__dict__

        # 如果日志中包含异常信息，格式化异常信息并添加到日志末尾
        if record.exc_info:
            if not record.exc_text:
                # 如果异常文本为空，则生成异常的字符串描述
                record.exc_text = self.formatException(record.exc_info)
        if record.exc_text:
            # 将异常信息插入到日志内容中
            lines = [formatted.rstrip()]
            lines.extend(_safe_unicode(ln) for ln in record.exc_text.split('\n'))
            formatted = '\n'.join(lines)

        # 返回格式化后的日志，避免换行过多
        return formatted.replace("\n", "\n    ")

# 检查标准错误流（stderr）是否支持颜色输出
def _stderr_supports_color():
    color = False
    # 如果 curses 存在，且标准错误流支持颜色，则返回 True
    if curses and hasattr(sys.stderr, 'isatty') and sys.stderr.isatty():
        try:
            curses.setupterm()  # 初始化 curses 终端设置
            # 检查终端是否支持颜色
            if curses.tigetnum("colors") > 0:
                color = True
        except Exception:
            pass
    return color

# 定义可以转换为 Unicode 类型的变量类型
_TO_UNICODE_TYPES = (unicode_type, type(None))

# 将字节串转换为 Unicode 字符串
def to_unicode(value):
    if isinstance(value, _TO_UNICODE_TYPES):
        return value  # 如果已经是 Unicode 类型或 None，直接返回
    if not isinstance(value, bytes):
        raise TypeError(
            "Expected bytes, unicode, or None; got %r" % type(value))
    # 如果是字节串，则解码为 Unicode 字符串
    return value.decode("utf-8")

# 安全转换函数，确保字节串或字符串能够正确转换为 Unicode，无法转换时返回字节串的原始表示
def _safe_unicode(s):
    try:
        return to_unicode(s)  # 尝试将字符串转换为 Unicode
    except UnicodeDecodeError:
        return repr(s)  # 如果解码失败，返回字符串的原始字面表示

# 设置日志记录器
def setup_logger(name=__name__, logfile=None, level=logging.DEBUG):
    logger = logging.getLogger(name) # 获取或创建日志记录器
    # 禁止传播日志到父日志记录器
    logger.propagate = False
    # 设置日志记录器的日志级别
    logger.setLevel(level)

    # 移除所有旧的日志处理器，确保日志配置更新
    for handler in list(logger.handlers):
        logger.removeHandler(handler)

    # 创建一个控制台输出的日志处理器
    stream_handler = logging.StreamHandler()
    # 设置日志处理器的级别
    stream_handler.setLevel(level)

    # 使用自定义的 LogFormatter 格式化日志内容
    formatter = LogFormatter()
    # 设置日志处理器的格式
    stream_handler.setFormatter(formatter)

    # 将日志处理器添加到日志记录器中
    logger.addHandler(stream_handler)

    # 如果指定了日志文件路径，创建文件日志处理器
    if logfile:
        filehandler = logging.FileHandler(logfile, mode="w")
        # 设置文件日志的最低级别
        filehandler.setLevel(logging.NOTSET)
        filehandler.setFormatter(formatter)
        logger.addHandler(filehandler)

    return logger
