import time as t

########################################
# GLOBAL SETTING
########################################
REGRESSION = False
ORDINAL_REGRESSION = False

########################################
# SCLS
########################################
# sample universe file path
def get_output_dir(test_id):
    return OUTPUT_DIR + str(test_id) + '/'


def get_model_output_dir(test_id):
    return OUTPUT_DIR + str(test_id) + '/model/'


def get_test_output_dir(test_id, test_period, train_frequency=None):
    if train_frequency is None:
        return OUTPUT_DIR + str(test_id) + f"/test_{to_datef(test_period)}/"
    else:
        return OUTPUT_DIR + str(test_id) + f"/test_{to_datef(test_period)}_{train_frequency}/"

# SAMPLE_UNIVERSE_PATH = "./input/sample_ghz_only.pickle"
SAMPLE_UNIVERSE_PATH = "./input/sample_universe.pickle"

# output file directory
OUTPUT_DIR = './output/'
PRED_RSLT_FILE = "pred_rslt.pickle"

# pred_rslt columns
PERMNO = 'permno'
VALUE = 'mcap'
RET1M = 'ret1m'
Y_TRU = 'y_tru'
Y_PRE = 'y_pre'

SIZE = 'size'
CLASS = 'label'
MCAP = 'cap'
FRET1M = 'target_ret_1'

PRED_RSLT = [PERMNO, VALUE, RET1M, Y_TRU, Y_PRE]

########################################
# PORTFOLIO
########################################
# ls (long, short)
LONG = 'long'
SHORT = 'short'
LS = [LONG, SHORT]

# weight_scheme (mcap-weighted, equal-weighted)
VW = 'vw'
EW = 'ew'
WEIGHT_SCHEME = [VW, EW]

# position columns
POSITION = [RET1M, VALUE, PERMNO]

ALL = 'All'
ALL_EXCL_MICRO = 'All_excl_micro'
ALL_EXCL_NYSE_MICRO = 'All_excl_nyse_micro'
LARGE = 'Large'
SMALL = 'Small'
LARGE_NYSE = 'Large_nyse'
SMALL_NYSE = 'Small_nyse'

EQUITY_FILTER = [ALL, ALL_EXCL_MICRO, ALL_EXCL_NYSE_MICRO, LARGE, SMALL, LARGE_NYSE, SMALL_NYSE]


########################################
# RECLASSIFICATION
########################################
ON_ORG = 'Org'
ON_RANK = 'Rank'
ON_PROB = 'Prob'
ON_PROB_DIFF = 'PrDf'
ON_RETURN = 'Return'
ON_SHARPE = 'Sharpe'
ON_EXTERNAL = 'External'
BY_JT = 'JT'

RECLS_METHOD = [ON_ORG, ON_RANK, ON_PROB, ON_PROB_DIFF, ON_RETURN, ON_SHARPE, ON_EXTERNAL, BY_JT]

########################################
# DICTIONARY
########################################
DICT = {'output_dir': OUTPUT_DIR,
        'pred_rslt_file': PRED_RSLT_FILE,
        'pred_rslt': PRED_RSLT,
        'ls':LS,
        'weight_scheme':WEIGHT_SCHEME,
        'position':POSITION,
        'equity_filter':EQUITY_FILTER,
        'recls_method': RECLS_METHOD,
        }


########################################
# SAMPLE
########################################
BASE_YEAR = 1926
BASE_MONTH = 1


def to_month_(yyyymm):
    if type(yyyymm) == str:
        year = int(yyyymm[:4])
        mon = int(yyyymm[-2:])
    else:
        year = int(yyyymm/100)
        mon = yyyymm%100
    month = 12 * (year-BASE_YEAR) + mon - BASE_MONTH
    return month


def to_month(yyyymm):
    """Conver dates to months: eg:
        yyyymm: 197505, '197505', '1975-05', '1975/05', or an iterable of these.
    """
    if type(yyyymm) in (str, int):
        return to_month_(yyyymm)
    else:
        return [to_month_(ym) for ym in yyyymm]


def to_date_(month, gap=''):
    year = BASE_YEAR + int(month/12)
    mon = BASE_MONTH + month % 12
    if mon > 12: year += 1; mon = 1
    return f'{year}{gap}{mon:02}'


def to_date(month, gap=''):
    if type(month) is int:
        return to_date_(month, gap)
    else:
        return [to_date_(m, gap) for m in month]


def to_dates(month, gap='', dgap='-'):
    if type(month) is int:
        return to_date_(month, gap)
    else:
        return dgap.join(to_date_(m, gap) for m in month)


def to_datef(month):
    # for file names
    return to_dates(month,'','_')


def log(str, headmsg=None):
    if headmsg is None:
        header = f"[{t.strftime('%Y/%m/%d %H:%M', t.localtime())}] "
    else:
        header = f"[{t.strftime('%Y/%m/%d %H:%M', t.localtime())}: {headmsg}] "
    print(header + str)


TEXT_WIDTH=80
RULE0 = "#" * TEXT_WIDTH
RULE1 = "*" * TEXT_WIDTH
RULE2 = "-" * TEXT_WIDTH

def start_timer(msg='', test_id=None):
    global tstart, tprev, testid
    tstart = t.perf_counter()
    tprev = tstart
    log(f"Timer On: {msg}", test_id)

def elapsed_time(msg='', test_id=None):
    global tstart, tprev
    tnow = t.perf_counter()
    m, s = divmod(int(tnow - tstart + 1), 60)
    h, m = divmod(m, 60)
    log(f"Elapsed [{h:d}:{m:02d}:{s:02d}, {tnow - tprev:0.3f}]: {msg}", test_id)
    tprev = tnow


class Struct:
    def __init__(self, attr:dict=None):
        # dict to attributes
        if attr is not None:
            for k in attr:
                self.__dict__[k] = attr[k]

    def __str__(self):
        return str(self.__dict__)

    def __getitem__(self, k):
        return self.__dict__[k]

    def __setitem__(self, k, value):
        self.__dict__[k] = value

    def copy(self):
        return Struct(vars(self))


class IterStruct(Struct):
    def __init__(self, attr:dict):
        super().__init__(attr)
        self.keys = list(attr.keys())
        self.idx = 0
        self.nkey = len(self.keys)

    def __getitem__(self, k):
        if type(k) == str:
            return self.__dict__[k]
        else:  # int
            return self.__dict__[self.keys[k]]

    def __iter__(self):
        return self

    def __next__(self):
        if self.idx == self.nkey:
            self.idx = 0
            raise StopIteration
        else:
            self.idx += 1
            return self.__dict__[self.keys[self.idx - 1]]

# https://github.com/vega/vega/wiki/Scales#scale-range-literals
COLOR10 = IterStruct(dict(
    blue = '#1f77b4',
    orange = '#ff7f0e',
    green = '#2ca02c',
    red = '#d62728',
    purple = '#9467bd',
    brown = '#8c564b',
    pink = '#e377c2',
    grey = '#7f7f7f',
    mustard = '#bcbd22',
    sky = '#17becf'
))

COLOR20 = IterStruct(dict(
    blue1 = '#1f77b4',
    blue0 = '#aec7e8',
    orange1 = '#ff7f0e',
    orange0 = '#ffbb78',
    green1 = '#2ca02c',
    green0 = '#98df8a',
    red1 = '#d62728',
    red0 = '#ff9896',
    purple1 = '#9467bd',
    purple0 = '#c5b0d5',
    brown1 = '#8c564b',
    brown0 = '#c49c94',
    pink1 = '#e377c2',
    pink0 = '#f7b6d2',
    grey1 = '#7f7f7f',
    grey0 = '#c7c7c7',
    mustard1 = '#bcbd22',
    mustard0 = '#dbdb8d',
    sky1 = '#17becf',
    sky0 = '#9edae5',
))


def class_name(cls, num_class):
    if cls==0: return 'H'
    elif cls == num_class-1: return 'L'
    elif cls == num_class: return 'H-L'
    else: return str(cls+1)


def class_names(num_class):
    return [class_name(cls, num_class) for cls in range(num_class)]


