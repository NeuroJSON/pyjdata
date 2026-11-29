"""pyjdata - encode and decode Python data structrues using portable JData formats

This module provides an encoder and a decoder to convert a python/numpy native
data structure into a JData-compatible structure, or decode JData constructs to
restore python native data.

    import jdata as jd

    jdata = jd.encode(pydata)
    newpydata = jd.decode(jdata)

    jd.save(jdata,filename)
    jdata=jd.load(filename)

The function ``encode`` converts the below python/numpy/pandas data types
into JData compatible dict-based objects

* python dict objects ==> unchanged (JData/JSON objects)
* python string objects ==> unchanged (JData/JSON strings)
* python unicode objects ==> unchanged (JData/JSON strings)
* python numeric objects ==> unchanged (JData/JSON values)
* python list objects ==> unchanged (JData/JSON arrays)
* python tuple objects ==> unchanged (JData/JSON arrays)
* python range objects ==> unchanged (JData/JSON arrays)
* python bytes/bytearray objects ==> unchanged (JData/JSON bytestream)
* python set objects ==> unchanged (JData/JSON arrays)
* python complex numbers and complex arrays ==> JData complex array objects
* numpy.ndarray objects ==> JData array objects (object, string, structured and
  datetime arrays included)
* arrays of other libraries (torch, cupy, jax, PIL, ... anything with __array__,
  __dlpack__ or the buffer protocol) ==> JData array objects
* tables (pandas, polars, pyarrow, or anything with __dataframe__ or
  __arrow_c_stream__) ==> JData table objects (_TableData_)
* labeled arrays (xarray.DataArray, pandas.Series) ==> JData arrays with _ArrayLabel_,
  _ArrayCoords_ and _ArrayUnits_
* categoricals ==> JData enumerations (_EnumKey_/_EnumValue_)
* dataclasses, attrs classes, pydantic models, namedtuples ==> JData objects
* objects with a __jdata__() method, and classes added with register()

The class of a converted object is kept in "_DataInfo_"; decode(..., restore=True)
rebuilds it, for the classes jdata knows and those added with register().

The JData-encoded data object can then be decoded using ``decode``
to restore the original data types

Copyright (c) 2019-2026 Qianqian Fang <q.fang at neu.edu>
"""

from . import jdata
from . import jfile
from . import jdictionary
from . import csvtsv
from . import h5
from . import jnifti
from . import jgifti
from . import jeeg
from . import jctf
from . import jfiff
from . import jmef3
from . import jpath
from . import jschema
from . import njprep
from . import neurojson
from . import zlibmt
from . import njcas
from . import njdigest
from . import njbids
from . import njcouch
from . import njdoi
from . import jtypes

# Re-export all public functions from submodules
from .jdata import *
from .jfile import *
from .jdictionary import *
from .csvtsv import *
from .h5 import *
from .jnifti import *
from .jgifti import *
from .jeeg import *
from .jctf import *
from .jfiff import *
from .jmef3 import *
from .jpath import *
from .jschema import *
from .njprep import *
from .neurojson import *
from .zlibmt import *
from .njcas import *
from .njdigest import *
from .njbids import *
from .njcouch import *
from .njdoi import *
from .jtypes import *

# njcli is deliberately not star-imported: its `main` is a console entry point,
# not part of the library API.

__version__ = "0.9.7"
__all__ = (
    jdata.__all__
    + jfile.__all__
    + jdictionary.__all__
    + csvtsv.__all__
    + h5.__all__
    + jnifti.__all__
    + jgifti.__all__
    + jeeg.__all__
    + jctf.__all__
    + jfiff.__all__
    + jmef3.__all__
    + jpath.__all__
    + jschema.__all__
    + njprep.__all__
    + neurojson.__all__
    + zlibmt.__all__
    + njcas.__all__
    + njdigest.__all__
    + njbids.__all__
    + njcouch.__all__
    + njdoi.__all__
    + jtypes.__all__
    + [
        "jdata",
        "jfile",
        "jdictionary",
        "csvtsv",
        "h5",
        "jnifti",
        "jgifti",
        "jeeg",
        "jctf",
        "jfiff",
        "jmef3",
        "jpath",
        "jschema",
        "neurojson",
        "njprep",
        "zlibmt",
        "njcas",
        "njdigest",
        "njbids",
        "njcouch",
        "njdoi",
        "jtypes",
    ]
)

__license__ = """Apache license 2.0, Copyright (c) 2019-2026 Qianqian Fang"""
