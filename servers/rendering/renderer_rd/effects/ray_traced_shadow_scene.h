/**************************************************************************/
/*  ray_traced_shadow_scene.h                                             */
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

#pragma once

#include "core/templates/local_vector.h"
#include "servers/rendering/rendering_device.h"
#include "servers/rendering/rendering_server_enums.h"

namespace RendererRD {

// Acceleration structure with all the geometry that can cast ray traced shadows.
class RayTracedShadowScene {
	// Keeps coordinates small. They only change when the camera moves this far, so nothing has to be updated if only the camera moves.
	static constexpr real_t ORIGIN_STEP = 256.0;

	struct Caster {
		RID blas;
		Transform3D transform;
		RSE::CullMode cull_mode = RSE::CULL_MODE_BACK;

		bool operator!=(const Caster &p_other) const {
			return blas != p_other.blas || transform != p_other.transform || cull_mode != p_other.cull_mode;
		}
	};

	RID tlas;
	uint32_t max_caster_count = 0;
	LocalVector<Caster> casters;
	uint32_t caster_count = 0;
	Vector3 origin;
	uint64_t blas_version = 0;
	bool dirty = true;

	void _free();

public:
	void begin(const Vector3 &p_camera_position);
	void add_caster(RID p_blas, const Transform3D &p_transform, RSE::CullMode p_cull_mode);
	// `p_blas_version` must change every time any BLAS is built, as this invalidates the ones that use it.
	void end(uint64_t p_blas_version);

	RID get_acceleration_structure() const { return tlas; }
	// Position in the world of the origin of the acceleration structure.
	Vector3 get_origin() const { return origin; }

	~RayTracedShadowScene();
};

} // namespace RendererRD
