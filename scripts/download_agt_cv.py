"""AGT-CV resmî arşivinin dosya dizinini HTTP Range ile çıkarır; ham kayıtları indirmez."""

import argparse
from collections import OrderedDict
import http.client
import io
import json
from pathlib import Path
import ssl
import struct
import zlib
import hashlib
import shutil
import subprocess
from urllib.parse import urlsplit
import rarfile
import truststore

SOURCE = 'https://research.coe.drexel.edu/shared/ece/imaple/AGT-CV/20260318_140904_dataset.rar'


class RangeReader(io.RawIOBase):
    """Bağlantıyı tekrar kullanır; istenen aralık dışına sessiz tam indirme yapmaz."""
    def __init__(self,url):
        parsed=urlsplit(url)
        if parsed.scheme != 'https': raise ValueError('HTTPS kaynağı gerekli.')
        self.host,self.path=parsed.netloc,parsed.path+('?' + parsed.query if parsed.query else '')
        self.context=truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        self.connection=None
        self.position,self.cache,self.downloaded_bytes=0,OrderedDict(),0
        data,headers=self.fetch(0,0)
        self.length=int(headers['Content-Range'].split('/')[-1])

    def fetch(self,start,end):
        for attempt in range(3):
            try:
                if self.connection is None:
                    self.connection=http.client.HTTPSConnection(self.host,timeout=60,context=self.context)
                self.connection.request('GET',self.path,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity'})
                response=self.connection.getresponse()
                if response.status != 206 or not response.getheader('Content-Range','').startswith(f'bytes {start}-{end}/'):
                    response.close()
                    raise ValueError('Sunucu istenen HTTP Range aralığını sağlamıyor.')
                headers=response.headers
                data=response.read()
                if len(data) != end-start+1: raise OSError('Eksik uzak arşiv aralığı.')
                self.downloaded_bytes+=len(data)
                return data,headers
            except (OSError,http.client.HTTPException):
                if self.connection: self.connection.close()
                self.connection=None
                if attempt == 2: raise

    def readable(self): return True
    def seekable(self): return True
    def tell(self): return self.position
    def seek(self,offset,whence=0):
        self.position=offset if whence == 0 else self.position+offset if whence == 1 else self.length+offset
        if self.position < 0: raise ValueError('Negatif arşiv konumu.')
        return self.position
    def read(self,size=-1):
        size=min(self.length-self.position,size if size >= 0 else self.length-self.position)
        chunks=[]
        while size > 0:
            block,offset=divmod(self.position,65536)
            if block not in self.cache:
                start=block*65536
                self.cache[block]=self.fetch(start,min(start+65535,self.length-1))[0]
                if len(self.cache)>16: self.cache.popitem(last=False)
            self.cache.move_to_end(block)
            data=self.cache[block][offset:offset+size]
            chunks.append(data); self.position+=len(data); size-=len(data)
        return b''.join(chunks)
    def close(self):
        if self.connection: self.connection.close()
        super().close()


def read_header(data,offset=0):
    """RAR5 başlık uzunluğunu ve CRC32 değerini doğrular."""
    size,pos=rarfile.load_vint(data,offset+4)
    end=pos+size
    if end>len(data) or zlib.crc32(data[offset+4:end]) != struct.unpack_from('<I',data,offset)[0]:
        raise ValueError('RAR5 başlık özeti veya uzunluğu geçersiz.')
    kind,pos=rarfile.load_vint(data,pos)
    flags,pos=rarfile.load_vint(data,pos)
    extra,pos=rarfile.load_vint(data,pos) if flags&1 else (0,pos)
    packed,pos=rarfile.load_vint(data,pos) if flags&2 else (0,pos)
    return kind,flags,extra,packed,pos,end


def file_record(data,origin):
    kind,flags,extra,packed,pos,end=read_header(data)
    if kind not in (2,3): return None
    file_flags,pos=rarfile.load_vint(data,pos)
    size,pos=rarfile.load_vint(data,pos)
    _,pos=rarfile.load_vint(data,pos)
    if file_flags&2: pos+=4
    file_crc32=None
    if file_flags&4:
        file_crc32=struct.unpack_from('<I',data,pos)[0]; pos+=4
    compression,pos=rarfile.load_vint(data,pos)
    _,pos=rarfile.load_vint(data,pos)
    length,pos=rarfile.load_vint(data,pos)
    name=data[pos:pos+length].decode('utf-8')
    return {'name':name,'size':size,'compressed':packed,'offset':origin,'data_offset':origin+end,
            'compression':(compression>>7)&7,'solid':bool(compression&64),
            'file_crc32':file_crc32,
            'header_sha256':__import__('hashlib').sha256(data[:end]).hexdigest(),'kind':kind}


def quick_index(remote):
    """RARLAB Quick Open dizinini okur; gerçek başlıklar indirmeden önce karşılaştırılır."""
    remote.seek(0); main=remote.read(4096)
    if main[:8] != b'Rar!\x1a\x07\x01\x00': raise ValueError('RAR5 arşivi gerekli.')
    kind,_,extra,_,pos,end=read_header(main,8)
    if kind != 1: raise ValueError('RAR ana başlığı bulunamadı.')
    main_flags,_=rarfile.load_vint(main,pos)
    if main_flags&4: raise ValueError('Solid arşivden bağımsız örnek çıkarılamaz.')
    pos=end-extra; quick=None
    while pos<end:
        size,pos=rarfile.load_vint(main,pos); record_end=pos+size
        typ,pos=rarfile.load_vint(main,pos)
        if typ==1:
            flags,pos=rarfile.load_vint(main,pos)
            if flags&1:
                quick,pos=rarfile.load_vint(main,pos); quick+=8
        pos=record_end
    if not quick: raise ValueError('Arşiv Quick Open dizini sağlamıyor.')
    remote.seek(quick); header=remote.read(4096)
    record=file_record(header,quick)
    if record['kind'] != 3 or record['name'] != 'QO' or record['compression'] != 0:
        raise ValueError('Sıkıştırılmamış QO dizini gerekli.')
    remote.seek(record['data_offset']); data=remote.read(record['compressed'])
    entries=[]; pos=0
    while pos<len(data):
        start=pos; size,pos=rarfile.load_vint(data,pos+4); end=pos+size
        if end>len(data) or zlib.crc32(data[start+4:end]) != struct.unpack_from('<I',data,start)[0]:
            raise ValueError('QO kayıt özeti uyuşmuyor.')
        flags,pos=rarfile.load_vint(data,pos)
        distance,pos=rarfile.load_vint(data,pos)
        length,pos=rarfile.load_vint(data,pos)
        if flags or pos+length != end: raise ValueError('Desteklenmeyen QO kayıt yapısı.')
        cached=file_record(data[pos:pos+length],quick-distance)
        if cached and cached['kind']==2: entries.append(cached)
        pos=end
    return entries


def extract_member(index,entry,destination):
    """Önbellek başlığı gerçek başlıkla aynıysa tek üyeyi dosyaya açar."""
    target=Path(destination)
    if target.exists(): raise FileExistsError('Mevcut veri üzerine yazılmaz.')
    destination=target.with_suffix(target.suffix+'.part')
    if entry.get('solid'): raise ValueError('Solid üye desteklenmiyor.')
    destination.parent.mkdir(parents=True,exist_ok=True)
    with RangeReader(index['url']) as remote:
        if remote.length != index['archive_bytes']: raise ValueError('Uzak arşiv boyutu değişti.')
        header=remote.fetch(entry['offset'],entry['data_offset']-1)[0]
        if hashlib.sha256(header).hexdigest() != entry['header_sha256']:
            raise ValueError('QO ve gerçek dosya başlığı uyuşmuyor.')
        actual=file_record(header,entry['offset'])
        if any(actual[key] != entry[key] for key in ('name','size','compressed','compression','solid')):
            raise ValueError('Gerçek arşiv üyesi dizinle uyuşmuyor.')
        payload=remote.fetch(entry['data_offset'],entry['data_offset']+entry['compressed']-1)[0]
    if entry['compression']==0:
        if len(payload) != entry['size']: raise ValueError('Ham üye boyutu uyuşmuyor.')
        destination.write_bytes(payload)
    else:
        tar=shutil.which('tar')
        if not tar: raise OSError('RAR5 destekli tar/libarchive gerekli.')
        # Temiz ana başlık QO ofseti taşımaz; yalnız istenen üye stdout'a açılır.
        body=b'\x03\x01\x00\x00'
        main=struct.pack('<I',zlib.crc32(body))+body
        end_body=b'\x03\x05\x00\x00'
        ending=struct.pack('<I',zlib.crc32(end_body))+end_body
        subset=destination.with_suffix(destination.suffix+'.subset.rar')
        subset.write_bytes(b'Rar!\x1a\x07\x01\x00'+main+header+payload+ending)
        try:
            with destination.open('wb') as stream:
                subprocess.run([tar,'-xOf',str(subset),entry['name']],stdout=stream,stderr=subprocess.PIPE,check=True)
            if destination.stat().st_size != entry['size']: raise ValueError('Açılan üye boyutu uyuşmuyor.')
        except Exception:
            destination.unlink(missing_ok=True)
            raise
        finally: subset.unlink(missing_ok=True)
    if actual['file_crc32'] is not None and zlib.crc32(destination.read_bytes()) != actual['file_crc32']:
        destination.unlink(missing_ok=True)
        raise ValueError('Açılan üyenin RAR veri CRC32 değeri uyuşmuyor.')
    destination.replace(target)
    return target


def index_archive(destination,url=SOURCE):
    destination=Path(destination)
    if destination.exists(): raise FileExistsError('Yeni bir dizin kayıt dosyası seçin.')
    destination.parent.mkdir(parents=True,exist_ok=True)
    entries=[]
    with RangeReader(url) as remote:
        entries=quick_index(remote)
        result={'url':url,'archive_bytes':remote.length,'index_download_bytes':remote.downloaded_bytes,
                'index_kind':'RAR5 Quick Open cached headers; original headers must match at extraction',
                'solid':False,'entries':entries}
        destination.write_text(json.dumps(result,indent=2),encoding='utf-8')
        print('Saved',len(entries),'entries',destination,flush=True)
        return result


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--index-output',type=Path,default=Path('data/datasets/agt_cv/archive_index.json'))
    parser.add_argument('--url',default=SOURCE)
    parser.add_argument('--member')
    parser.add_argument('--output',type=Path)
    args=parser.parse_args()
    if args.member:
        if not args.output: parser.error('--member için --output gerekli.')
        index=json.loads(args.index_output.read_text(encoding='utf-8'))
        found=[entry for entry in index['entries'] if entry['name']==args.member]
        if len(found)!=1: parser.error('Üye dizinde tekil olarak bulunamadı.')
        print(extract_member(index,found[0],args.output))
    else:
        index_archive(args.index_output,args.url)
