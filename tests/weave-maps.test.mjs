import {test} from 'node:test'
import assert from 'node:assert/strict'
import {weaveMaps} from '../operators/weave-maps.mjs'
test('SVG masks follow Blender UV direction with independent RGB channels', async()=>{
 const upper='<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><rect width="8" height="4" fill="white"/></svg>'
 const rgb=await weaveMaps([upper,null,upper],8,8)
 assert.equal(rgb.length,192)
 assert.deepEqual([...rgb.subarray(0,3)],[0,0,0])
 assert.deepEqual([...rgb.subarray(-3)],[255,0,255])
 await assert.rejects(weaveMaps([],8,8))
})
