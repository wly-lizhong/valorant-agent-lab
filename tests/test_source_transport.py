import base64
import contextlib
import json
import socketserver
import threading
import numpy as np
import pytest
from valorant_lab.protocol import RpcClient
from valorant_lab.sequence.full_source import raw_frame


@contextlib.contextmanager
def wire_server(reply):
    class Handler(socketserver.StreamRequestHandler):
        def handle(self):
            while line := self.rfile.readline():
                header,payload=reply(json.loads(line))
                self.wfile.write(json.dumps(header).encode()+b'\n')
                for start in range(0,len(payload),7):self.wfile.write(payload[start:start+7])
                if header.get('truncated_for_test'):break
    server=socketserver.TCPServer(('127.0.0.1',0),Handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:yield server.server_address[1]
    finally:server.shutdown();server.server_close();thread.join(2)


def binary_reply(request):
    payload=bytes([0,10,13,255,123,125,12,14,32,7,request['id'],11])
    frame=dict(protocol='csgo-full-v1',rgb_transport='raw-bytes-v1',width=2,height=2,rgb=None)
    return dict(id=request['id'],ok=True,frame=frame,binary_rgb_bytes=len(payload)),payload


def test_binary_frame_and_next_reply_keep_byte_alignment():
    with wire_server(binary_reply) as port:
        client=RpcClient(port);client.allow_binary_rgb=True;client.measure_timing=True
        try:
            for index in (1,2,3):
                frame=client.call('source_observe')['frame'];actual=raw_frame(frame)
                legacy={**frame,'rgb_transport':'base64-json-v1','rgb':base64.b64encode(frame['_rgb_bytes']).decode()}
                assert actual.tobytes()[-2]==index
                np.testing.assert_array_equal(actual,raw_frame(legacy))
                t=client.last_timing
                assert t['send_wall']<=t['header_received_wall']<=t['header_parsed_wall']<=t['received_wall']<=t['parsed_wall']
                assert t['binary_rgb_bytes']==12
        finally:client.close()


@pytest.mark.parametrize('mode',['unsolicited','size','protocol','truncated','oversized'])
def test_invalid_binary_response_fails_without_becoming_pixels(mode):
    def reply(request):
        header,payload=binary_reply(request)
        if mode=='size':header['frame']['width']=3
        if mode=='protocol':header['frame']['protocol']='other'
        if mode=='truncated':payload=payload[:4];header['truncated_for_test']=True
        if mode=='oversized':header['binary_rgb_bytes']=17*1024*1024
        return header,payload
    with wire_server(reply) as port:
        client=RpcClient(port);client.allow_binary_rgb=mode!='unsolicited'
        try:
            with pytest.raises(RuntimeError):client.call('source_observe')
        finally:client.close()


def test_reset_negotiates_transport_on_a_replaced_client():
    from types import SimpleNamespace
    from valorant_lab.sequence.full_source import FullSourceEnv
    class Reconnected:
        allow_binary_rgb=False
        measure_timing=False
        def call(self,command,**payload):
            assert command=='source_reset' and payload['rgb_transport']=='raw-bytes-v1'
            assert self.allow_binary_rgb and self.measure_timing
            return {'frame':{'rgb_transport':'raw-bytes-v1'}}
    env=FullSourceEnv.__new__(FullSourceEnv)
    env.env=SimpleNamespace(client=Reconnected());env.binary_rgb=True;env.verify_rgb=False
    env.reset(12042)
    assert env.seed==12042
