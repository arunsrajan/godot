/**************************************************************************/
/*  ray_traced_shadow_scene.cpp                                           */
/**************************************************************************/
/*                         This file is part of:                          */
/*                             GODOT ENGINE                               */
/*                        https://godotengine.org                         */
/**************************************************************************/
/* Copyright (c) 2014-present Godot Engine contributors (see AUTHORS.md). */
/* Copyright (c) 2007-2014 Juan Linietsky, Ariel Manzur.                  */
/*                                                                        */
/* Permission is hereby granted, free of charge, to any person obtaining  */
/* a copy of this software and associated documentation files (the        */
/* "Software"), to deal in the Software without restriction, including    */
/* without limitation the rights to use, copy, modify, merge, publish,    */
/* distribute, sublicense, and/or sell copies of the Software, and to     */
/* permit persons to whom the Software is furnished to do so, subject to  */
/* the following conditions:                                              */
/*                                                                        */
/* The above copyright notice and this permission notice shall be         */
/* included in all copies or substantial portions of the Software.        */
/*                                                                        */
/* THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND,        */
/* EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF     */
/* MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. */
/* IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY   */
/* CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT,   */
/* TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE      */
/* SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.                 */
/**************************************************************************/

#include "ray_traced_shadow_scene.h"

using namespace RendererRD;

void RayTracedShadowScene::_free() {
	if (tlas.is_valid()) {
		RD::get_singleton()->free_rid(tlas);
		tlas = RID();
	}
}

void RayTracedShadowScene::begin(const Vector3 &p_camera_position) {
	const Vector3 new_origin = p_camera_position.snappedf(ORIGIN_STEP);
	if (origin != new_origin) {
		origin = new_origin;
		dirty = true;
	}
	caster_count = 0;
}

void RayTracedShadowScene::add_caster(RID p_blas, const Transform3D &p_transform, RSE::CullMode p_cull_mode) {
	if (Math::is_zero_approx(p_transform.basis.determinant() * 1e9)) {
		return; // The transform must be invertible.
	}

	Caster caster;
	caster.blas = p_blas;
	caster.transform = p_transform;
	caster.cull_mode = p_cull_mode;

	if (caster_count == casters.size()) {
		casters.push_back(caster);
		dirty = true;
	} else if (casters[caster_count] != caster) {
		casters[caster_count] = caster;
		dirty = true;
	}
	caster_count++;
}

void RayTracedShadowScene::end(uint64_t p_blas_version) {
	if (caster_count != casters.size()) {
		casters.resize(caster_count);
		dirty = true;
	}

	if (!dirty && tlas.is_valid() && blas_version == p_blas_version) {
		return;
	}

	if (tlas.is_null() || caster_count > max_caster_count) {
		_free();
		max_caster_count = Math::next_power_of_2(MAX(caster_count, 64u));
		tlas = RD::get_singleton()->tlas_create(max_caster_count, RD::ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT);
		ERR_FAIL_COND(tlas.is_null());
	}

	thread_local LocalVector<RD::AccelerationStructureInstance> instances;
	instances.resize(caster_count);
	for (uint32_t i = 0; i < caster_count; i++) {
		const Caster &caster = casters[i];
		RD::AccelerationStructureInstance &instance = instances[i];
		instance = RD::AccelerationStructureInstance();
		instance.transform = caster.transform;
		instance.transform.origin -= origin;
		instance.blas = caster.blas;
		// There are no hit shaders, but a range that is not empty is required.
		instance.hit_sbt_range = RD::HitShaderBindingTableRange(uint64_t(1) << 32);
		instance.flags = RD::ACCELERATION_STRUCTURE_INSTANCE_FORCE_OPAQUE_BIT;
		if (caster.cull_mode == RSE::CULL_MODE_DISABLED) {
			instance.flags.set_flag(RD::ACCELERATION_STRUCTURE_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT);
		} else if (caster.cull_mode == RSE::CULL_MODE_FRONT) {
			instance.flags.set_flag(RD::ACCELERATION_STRUCTURE_INSTANCE_TRIANGLE_FLIP_FACING_BIT);
		}
	}

	Error err = RD::get_singleton()->tlas_build(tlas, instances);
	if (err != OK) {
		_free();
		ERR_FAIL_MSG("Failed to update the acceleration structure used by ray traced shadows.");
	}
	blas_version = p_blas_version;
	dirty = false;
}

RayTracedShadowScene::~RayTracedShadowScene() {
	_free();
}
