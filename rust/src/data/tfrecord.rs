//! Minimal wire decoder for the published WebRED `tensorflow.Example` format.
//! No TensorFlow runtime is needed. CRC32C checks protect frame boundaries.
use super::Result;
use serde_json::{Map, Value};
use std::io::Read;

const fn crc_table() -> [u32; 256] {
    let mut table=[0;256];let mut i=0;
    while i<256 {let mut c=i as u32;let mut j=0;while j<8 {c=if c&1!=0 {(c>>1)^0x82f63b78} else {c>>1};j+=1;}table[i]=c;i+=1;}table
}
const CRC:[u32;256]=crc_table();
fn masked_crc(bytes:&[u8])->u32 {let mut crc=!0u32;for b in bytes {crc=CRC[((crc as u8)^b) as usize]^(crc>>8);}(!crc).rotate_right(15).wrapping_add(0xa282ead8)}
fn varint(bytes:&[u8],cursor:&mut usize)->Result<u64> {
    let mut n=0u64;for shift in (0..70).step_by(7) {let b=*bytes.get(*cursor).ok_or("truncated protobuf varint")?;*cursor+=1;
        if shift==63 && b>1 {return Err("protobuf integer overflow".into());}n|=((b&127) as u64)<<shift;if b&128==0 {return Ok(n);}}
    Err("invalid protobuf varint".into())
}
fn fields<'a>(mut bytes:&'a [u8],mut visitor:impl FnMut(u64,u8,&'a [u8],u64)->Result<()>)->Result<()> {
    while !bytes.is_empty() {let mut cursor=0;let tag=varint(bytes,&mut cursor)?;let wire=(tag&7) as u8;
        let mut value=0;let body=match wire {
            0=>{value=varint(bytes,&mut cursor)?;&bytes[0..0]},
            2=>{let size=usize::try_from(varint(bytes,&mut cursor)?).map_err(|_|"protobuf length overflow")?;let end=cursor.checked_add(size).ok_or("protobuf length overflow")?;
                let body=bytes.get(cursor..end).ok_or("truncated protobuf bytes")?;cursor=end;body},
            _=>return Err(format!("unsupported protobuf wire {wire}")),
        };visitor(tag>>3,wire,body,value)?;bytes=&bytes[cursor..];
    }Ok(())
}
fn feature(bytes:&[u8])->Result<Value> {
// Simplification X20 (operational limit): decode only WebRED's scalar bytes/int64 feature values; reject other protobuf feature kinds and multi-valued lists instead of implementing general TensorFlow Example support.
    let mut result=None;
    fields(bytes,|kind,wire,list,_| {
        if wire!=2 {return Err("invalid feature wire".into());}
        fields(list,|field,wire,body,n| {
            if field!=1 {return Err("unexpected feature list field".into());}
            let value=match (kind,wire) {
                (1,2)=>Value::String(std::str::from_utf8(body).map_err(|e|e.to_string())?.into()),
                // Int64List uses signed int64 (TensorFlow feature.proto), encoded as a
                // two's-complement varint rather than an unsigned count.
                (3,0)=>Value::from(n as i64),
                (3,2)=>{let mut i=0;let n=varint(body,&mut i)?;if i!=body.len() {return Err("multi-valued WebRED integer".into());}Value::from(n as i64)},
                _=>return Err("unsupported WebRED feature kind".into()),
            };if result.replace(value).is_some() {return Err("multi-valued WebRED feature".into());}Ok(())
        })
    })?;result.ok_or("empty WebRED feature".into())
}
pub fn decode_example(bytes:&[u8],id:usize)->Result<Value> {
    let mut values=Map::new();
    fields(bytes,|number,wire,features,_| {
        if number!=1 || wire!=2 {return Err("invalid Example features".into());}
        fields(features,|number,wire,entry,_| {
            if number!=1 || wire!=2 {return Err("invalid feature map".into());}
            let mut key=None;let mut value=None;
            fields(entry,|number,wire,body,_| {if wire!=2 {return Err("invalid map entry".into());}match number {
                1=>key=Some(std::str::from_utf8(body).map_err(|e|e.to_string())?.to_owned()),
                2=>value=Some(feature(body)?),_=>return Err("unexpected map field".into()),
            }Ok(())})?;
            let key=key.ok_or("missing feature key")?;if values.insert(key,value.ok_or("missing feature value")?).is_some() {return Err("duplicate feature".into());}Ok(())
        })
    })?;values.insert("id".into(),Value::String(id.to_string()));Ok(Value::Object(values))
}
/// Returns `None` only at a clean frame boundary. Buffer capacity is reused.
pub fn read_frame(reader:&mut impl Read,buffer:&mut Vec<u8>)->Result<bool> {
    let mut length=[0;8];let count=reader.read(&mut length[..1]).map_err(|e|e.to_string())?;if count==0 {return Ok(false);}
    reader.read_exact(&mut length[1..]).map_err(|e|e.to_string())?;let mut crc=[0;4];reader.read_exact(&mut crc).map_err(|e|e.to_string())?;
    if u32::from_le_bytes(crc)!=masked_crc(&length) {return Err("TFRecord length CRC mismatch".into());}
    let size=usize::try_from(u64::from_le_bytes(length)).map_err(|_|"TFRecord length overflow")?;
    if size>16*1024*1024 {return Err("WebRED frame exceeds 16 MiB".into());}
    buffer.resize(size,0);reader.read_exact(buffer).map_err(|e|e.to_string())?;reader.read_exact(&mut crc).map_err(|e|e.to_string())?;
    if u32::from_le_bytes(crc)!=masked_crc(buffer) {return Err("TFRecord data CRC mismatch".into());}Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scalar_int64_features_preserve_signed_values() {
        for value in [i64::MIN,-1,0,1,i64::MAX] {
            let mut encoded=Vec::new();let mut remaining=value as u64;
            while remaining>=128 {encoded.push((remaining as u8&127)|128);remaining>>=7;}
            encoded.push(remaining as u8);
            // Int64List.value accepts packed and unpacked varints.
            for packed in [false,true] {
                let mut list=vec![if packed {10}else{8}];
                if packed {list.push(encoded.len() as u8);}
                list.extend_from_slice(&encoded);
                let mut bytes=vec![26,list.len() as u8];bytes.extend_from_slice(&list);
                assert_eq!(feature(&bytes).unwrap().as_i64(),Some(value));
            }
        }
    }
}
