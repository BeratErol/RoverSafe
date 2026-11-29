"""RAR5 hızlı dizininde bozuk başlık veya içerik sessiz kabul edilmez."""

import hashlib
import importlib.util
import io
from pathlib import Path
import struct
import tempfile
import unittest
from unittest.mock import patch
import zlib


def vint(value):
    result=bytearray()
    while value>=128:
        result.append((value&127)|128); value>>=7
    result.append(value)
    return bytes(result)


def header(kind,payload,packed=None,extra=b''):
    flags=(2 if packed is not None else 0)|(1 if extra else 0)
    body=vint(kind)+vint(flags)+(vint(len(extra)) if extra else b'')
    body+=(vint(packed) if packed is not None else b'')+payload+extra
    encoded=vint(len(body))+body
    return struct.pack('<I',zlib.crc32(encoded))+encoded


@unittest.skipUnless(importlib.util.find_spec('rarfile') and importlib.util.find_spec('truststore'),'İsteğe bağlı veri bağımlılıkları yok')
class RemoteAerialArchiveTests(unittest.TestCase):
    def test_quick_open_index_preserves_real_offsets_and_checks_crc(self):
        from scripts.download_agt_cv import quick_index
        name=b'frame.jpg'; data=b'1234'; origin=100; quick=1024
        file=header(2,vint(4)+vint(len(data))+vint(0)+struct.pack('<I',zlib.crc32(data))
                    +vint(0)+vint(1)+vint(len(name))+name,len(data))
        cached=b'\0'+vint(quick-origin)+vint(len(file))+file
        encoded=vint(len(cached))+cached
        entry=struct.pack('<I',zlib.crc32(encoded))+encoded
        service=header(3,vint(0)+vint(len(entry))+vint(0)+vint(0)+vint(1)+vint(2)+b'QO',len(entry))
        locator=b'\1\1'+vint(quick-8)
        main=header(1,b'\0',extra=vint(len(locator))+locator)
        archive=bytearray(4096)
        archive[:8]=b'Rar!\x1a\x07\x01\0'; archive[8:8+len(main)]=main
        archive[origin:origin+len(file)+len(data)]=file+data
        archive[quick:quick+len(service)+len(entry)]=service+entry
        result=quick_index(io.BytesIO(archive))
        self.assertEqual(result[0]['offset'],origin)
        self.assertEqual(result[0]['name'],'frame.jpg')
        self.assertEqual(result[0]['header_sha256'],hashlib.sha256(file).hexdigest())
        archive[quick+len(service)+7]^=1
        with self.assertRaises(ValueError): quick_index(io.BytesIO(archive))

    def test_stored_member_content_crc_rejects_corruption(self):
        from scripts.download_agt_cv import extract_member,file_record
        correct=b'1234'; name=b'frame.jpg'
        raw=header(2,vint(4)+vint(4)+vint(0)+struct.pack('<I',zlib.crc32(correct))
                   +vint(0)+vint(1)+vint(len(name))+name,4)
        record=file_record(raw,100)
        class Remote:
            length=1000
            def __enter__(self): return self
            def __exit__(self,*args): pass
            def fetch(self,start,end): return (raw if start==100 else b'bad!',{})
        with tempfile.TemporaryDirectory() as directory,patch('scripts.download_agt_cv.RangeReader',return_value=Remote()):
            target=Path(directory)/'frame.jpg'
            with self.assertRaisesRegex(ValueError,'CRC32'):
                extract_member({'url':'https://example.invalid','archive_bytes':1000},record,target)
            self.assertFalse(target.exists())
